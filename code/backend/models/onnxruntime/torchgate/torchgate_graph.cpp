module;
#include <torch/types.h>
#include "net_graph.pb.h"

#include <cmath>

module rvc.core.api;
import std;
import rvc.models.dml;
import rvc.models.dml.native_graph;
extern "C++" {
#include "backend/models/onnxruntime/torchgate/torchgate_graph.h"
}

extern "C++" {
namespace rvc::models::dml {
namespace {
std::string reduce(NetGraph& g, const char* kind, const std::string& x) {
    auto& node = g.add(kind, x + "_" + kind, {x});
    auto* axes = node.add_attribute();
    axes->set_name("axes");
    axes->set_type(7);
    axes->add_ints(-1);
    return node.output(0);
}

std::string smooth(NetGraph& g, const std::string& x, const torch::Tensor& kernel, const std::string& name) {
    auto signal = g.op("Unsqueeze", {x, g.ints({1})});
    auto& node = g.add("Conv", name, {signal, g.weight(name + "_kernel", kernel)});
    auto* pads = node.add_attribute();
    pads->set_name("pads");
    pads->set_type(7);
    for (auto p : {(kernel.size(2)-1)/2, (kernel.size(3)-1)/2, kernel.size(2)/2, kernel.size(3)/2})
        pads->add_ints(p);
    return g.op("Squeeze", {name, g.ints({1})});
}
}

Gate open_gate(DmlBackend& backend, const core::TorchGate::Options& o, int64_t hop,
               const torch::Tensor& window, const torch::Tensor& smoothing_filter) {
    NetGraph g("torchgate");
    const int64_t n = o.n_fft, bins = n / 2 + 1, left = (n - window.numel()) / 2;
    auto padded_window = torch::constant_pad_nd(window, {left, n - window.numel() - left});
    // The one-sided DFT pseudoinverse weights DC and (for even n) Nyquist once.
    auto time = torch::arange(n, torch::kFloat64);
    auto angles = torch::arange(bins, torch::kFloat64).unsqueeze(1) * time * (-2.0 * std::numbers::pi / n);
    auto basis = torch::cat({angles.cos(), angles.sin()}).to(torch::kFloat32) * padded_window;
    auto factors = torch::full({bins}, 2.0f / n);
    factors[0] = 1.0f / n;
    if (n % 2 == 0) factors[bins-1] = 1.0f / n;
    auto inverse = (basis * torch::cat({factors, factors}).unsqueeze(1)).transpose(0, 1);
    auto transform = g.weight("forward_basis", basis);
    auto scalar = [&](const char* name, double value) { return g.weight(name, torch::tensor(static_cast<float>(value))); };
    auto mag = [&](const std::string& coeff) {
        auto real = g.channels(coeff, 0, bins), imag = g.channels(coeff, bins, 2*bins);
        return g.op("Sqrt", {g.op("Add", {g.op("Mul", {real,real}), g.op("Mul", {imag,imag})})});
    };
    g.shaped_input("frames", 1, {-1, n, -1});
    auto coeff = g.op("MatMul", {transform, "frames"});
    auto amplitude = mag(coeff);
    std::string mask;
    if (o.nonstationary) {
        auto kernel = torch::ones({1, 1, 1, o.n_movemean_nonstationary});
        auto mean = g.op("Div", {smooth(g, amplitude, kernel, "moving_sum"), scalar("count", o.n_movemean_nonstationary)});
        auto ratio = g.op("Div", {g.op("Sub", {amplitude, mean}), g.op("Add", {mean, scalar("eps", 1e-6)})});
        mask = g.op("Sigmoid", {g.op("Div", {g.op("Sub", {ratio, scalar("threshold", o.n_thresh_nonstationary)}),
                                             scalar("temperature", o.temp_coeff_nonstationary)})});
    } else {
        g.shaped_input("noise", 1, {-1, n, -1});
        g.shaped_input("bessel", 1, {1});
        auto eps = scalar("eps", std::numeric_limits<double>::epsilon());
        auto factor = scalar("db_scale", 20.0 / std::log(10.0)), floor = scalar("top_db", 40.0);
        auto db = [&](const std::string& x) {
            auto value = g.op("Mul", {g.op("Log", {g.op("Add", {x, eps})}), factor});
            return g.op("Max", {value, g.op("Sub", {reduce(g, "ReduceMax", value), floor})});
        };
        auto noise = db(mag(g.op("MatMul", {transform, "noise"})));
        auto mean = reduce(g, "ReduceMean", noise);
        auto delta = g.op("Sub", {noise, mean});
        auto variance = g.op("Mul", {reduce(g, "ReduceMean", g.op("Mul", {delta,delta})), "bessel"});
        auto threshold = g.op("Add", {mean, g.op("Mul", {g.op("Sqrt", {variance}), scalar("std_count", o.n_std_thresh_stationary)})});
        auto& cast = g.add("Cast", "binary_mask", {g.op("Greater", {db(amplitude), threshold})});
        auto* to = cast.add_attribute();
        to->set_name("to"); to->set_type(2); to->set_i(1);
        mask = "binary_mask";
    }
    auto one = scalar("one", 1);
    mask = g.op("Add", {g.op("Mul", {g.op("Sub", {mask, one}), scalar("decrease", o.prop_decrease)}), one});
    if (smoothing_filter.defined()) mask = smooth(g, mask, smoothing_filter, "smoothed");
    auto masked = g.op("Mul", {coeff, g.axis_op("Concat", {mask,mask}, 1)});
    auto output = g.op("MatMul", {g.weight("inverse_basis", inverse), masked});
    auto network = backend.open_network(g.shaped_output(output, {-1, n, -1}), "torchgate");
    return [network=std::move(network), n, hop, squared=padded_window.square(), stationary=!o.nonstationary]
           (const torch::Tensor& x, const std::optional<torch::Tensor>& noise) {
        auto frames = [n,hop](const torch::Tensor& input) {
            if (input.dim() != 2 || input.size(1) <= n/2) throw std::invalid_argument("TorchGate DirectML 输入长度不足以反射填充");
            return torch::reflection_pad1d(input.to(torch::kCPU, torch::kFloat32), {n/2,n/2})
                .unfold(1, n, hop).transpose(1,2);
        };
        std::vector<torch::Tensor> inputs{frames(x)};
        if (stationary) {
            if (noise && (noise->dim() != 2 || noise->size(0) != x.size(0))) throw std::invalid_argument("TorchGate 噪声批量大小不匹配");
            inputs.push_back(noise ? frames(*noise) : inputs.front());
            const auto count = inputs.back().size(2);
            inputs.push_back(torch::tensor({static_cast<float>(count) / (count-1)}));
        }
        auto decoded = network(inputs);
        const auto count = decoded.size(2), length = (count-1)*hop+n;
        auto fold = [=](const torch::Tensor& blocks) {
            return at::col2im(blocks, {1,length}, {1,n}, {1,1}, {0,0}, {1,hop})
                .select(1,0).select(1,0).slice(1,n/2,length-n/2);
        };
        auto norm = fold(squared.view({1,n,1}).expand({1,n,count}).contiguous());
        return (fold(decoded) / norm).to(x.options());
    };
}
} // namespace rvc::models::dml
} // extern "C++"
