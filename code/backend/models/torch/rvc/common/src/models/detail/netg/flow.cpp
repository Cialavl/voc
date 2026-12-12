module;
#include <torch/torch.h>

#include <cmath>

module rvc.models.detail.netg;
import std;

extern "C++" {
namespace rvc::models::detail::netg {
namespace {

/// RVC 的 SynthesizerTrnMs* 固定使用 ResidualCouplingBlock(inter, hidden, 5, 1, 3, gin)。
constexpr int64_t kFlowKernelSize = 5;
constexpr int64_t kFlowDilationRate = 1;
constexpr int64_t kFlowLayers = 3;
constexpr int64_t kFlowCount = 4;

WnParams load_wn(const WeightMap& weights, const std::string& prefix, int64_t hidden_channels) {
    WnParams wn;
    wn.hidden_channels = hidden_channels;
    wn.cond_layer = make_conv1d(weights, prefix + ".cond_layer", 0);
    wn.in_layers.reserve(static_cast<size_t>(kFlowLayers));
    wn.res_skip_layers.reserve(static_cast<size_t>(kFlowLayers));
    for (int64_t index = 0; index < kFlowLayers; ++index) {
        // dilation = dilation_rate ** i，padding = int((kernel * dilation - dilation) / 2)
        const int64_t dilation = static_cast<int64_t>(
            std::pow(static_cast<double>(kFlowDilationRate), static_cast<double>(index)));
        const int64_t padding = (kFlowKernelSize * dilation - dilation) / 2;
        wn.in_layers.push_back(make_conv1d(
            weights, prefix + ".in_layers." + std::to_string(index), padding, 1, dilation));
        wn.res_skip_layers.push_back(
            make_conv1d(weights, prefix + ".res_skip_layers." + std::to_string(index), 0));
    }
    return wn;
}

/// modules.py::ResidualCouplingLayer.forward(reverse=True)
torch::Tensor residual_coupling_reverse(const ResidualCouplingLayerParams& params,
                                        const torch::Tensor& x,
                                        const torch::Tensor& x_mask,
                                        const std::optional<torch::Tensor>& g) {
    auto x0 = x.slice(1, 0, params.half_channels);
    auto x1 = x.slice(1, params.half_channels, params.channels);
    auto h = conv1d_forward(x0, params.pre) * x_mask;
    h = wn_forward(params.wn, h, x_mask, g);
    auto stats = conv1d_forward(h, params.post) * x_mask;
    // mean_only=True：logs 恒为 0 → exp(-logs) == 1（精确恒等，省略该乘法）
    x1 = (x1 - stats) * x_mask;
    return torch::cat({x0, x1}, 1);
}

}  // namespace

ResidualCouplingBlock ResidualCouplingBlock::load(const WeightMap& weights,
                                                  const SynthesizerConfig& config) {
    ResidualCouplingBlock block;
    block.flows_.reserve(static_cast<size_t>(kFlowCount));
    for (int64_t index = 0; index < kFlowCount; ++index) {
        const std::string prefix = "flow.flows." + std::to_string(index * 2);
        ResidualCouplingLayerParams layer;
        layer.channels = config.inter_channels;
        layer.half_channels = config.inter_channels / 2;
        layer.pre = make_conv1d(weights, prefix + ".pre", 0);
        layer.post = make_conv1d(weights, prefix + ".post", 0);
        layer.wn = load_wn(weights, prefix + ".enc", config.hidden_channels);
        block.flows_.push_back(std::move(layer));
    }
    return block;
}

torch::Tensor wn_forward(const WnParams& params,
                         const torch::Tensor& x,
                         const torch::Tensor& x_mask,
                         const std::optional<torch::Tensor>& g) {
    const int64_t hidden = params.hidden_channels;
    torch::Tensor output = torch::zeros_like(x);
    torch::Tensor cond;
    if (g.has_value()) {
        cond = conv1d_forward(*g, params.cond_layer);  // [b, 2*hidden*n_layers, 1]
    }
    const int64_t n_layers = static_cast<int64_t>(params.in_layers.size());
    torch::Tensor current = x;
    for (int64_t index = 0; index < n_layers; ++index) {
        auto x_in = conv1d_forward(current, params.in_layers[static_cast<size_t>(index)]);
        torch::Tensor g_l;
        if (cond.defined()) {
            g_l = cond.slice(1, index * 2 * hidden, (index + 1) * 2 * hidden);
        } else {
            g_l = torch::zeros_like(x_in);
        }
        const auto in_act = x_in + g_l;
        auto acts = torch::tanh(in_act.slice(1, 0, hidden)) *
                    torch::sigmoid(in_act.slice(1, hidden, 2 * hidden));
        auto res_skip = conv1d_forward(acts, params.res_skip_layers[static_cast<size_t>(index)]);
        if (index < n_layers - 1) {
            current = (current + res_skip.slice(1, 0, hidden)) * x_mask;
            output = output + res_skip.slice(1, hidden, 2 * hidden);
        } else {
            output = output + res_skip;
        }
    }
    return output * x_mask;
}

void ResidualCouplingBlock::to(torch::Device device, torch::ScalarType dtype) {
    for (auto& flow : flows_) {
        move_conv1d_to(flow.pre, device, dtype);
        move_conv1d_to(flow.post, device, dtype);
        move_conv1d_to(flow.wn.cond_layer, device, dtype);
        for (auto& conv : flow.wn.in_layers) {
            move_conv1d_to(conv, device, dtype);
        }
        for (auto& conv : flow.wn.res_skip_layers) {
            move_conv1d_to(conv, device, dtype);
        }
    }
}

torch::Tensor ResidualCouplingBlock::reverse(const torch::Tensor& x,
                                             const torch::Tensor& x_mask,
                                             const std::optional<torch::Tensor>& g) const {
    torch::Tensor current = x;
    // Python：for flow in self.flows[::-1] → Flip3, RCL3, Flip2, RCL2, ..., Flip0, RCL0
    for (auto it = flows_.rbegin(); it != flows_.rend(); ++it) {
        current = torch::flip(current, {1});
        current = residual_coupling_reverse(*it, current, x_mask, g);
    }
    return current;
}

}  // namespace rvc::models::detail::netg
} // extern "C++"
