module;
#include <torch/torch.h>

#include <torch/nn/functional.h>

module rvc.models.detail.netg;
import std;

extern "C++" {
namespace rvc::models::detail::netg {
namespace {

std::string join(std::string_view prefix, std::string_view suffix) {
    std::string out{prefix};
    out += suffix;
    return out;
}

void check_param(const torch::Tensor& tensor, std::string_view name) {
    if (!tensor.defined()) {
        fail("weight tensor is undefined: " + std::string{name});
    }
    if (tensor.device().type() != c10::DeviceType::CPU) {
        fail("weight tensor is not on CPU: " + std::string{name});
    }
    if (tensor.scalar_type() != c10::ScalarType::Float) {
        fail("weight tensor is not float32: " + std::string{name});
    }
}

}  // namespace

void fail(const std::string& message) {
    throw std::runtime_error("net_g: " + message);
}

void move_conv1d_to(Conv1dParams& conv, torch::Device device, torch::ScalarType dtype) {
    conv.weight = move_tensor(conv.weight, device, dtype);
    conv.bias = move_tensor(conv.bias, device, dtype);
}

void move_conv_transpose1d_to(ConvTranspose1dParams& conv,
                              torch::Device device,
                              torch::ScalarType dtype) {
    conv.weight = move_tensor(conv.weight, device, dtype);
    conv.bias = move_tensor(conv.bias, device, dtype);
}

void move_linear_to(LinearParams& linear, torch::Device device, torch::ScalarType dtype) {
    linear.weight = move_tensor(linear.weight, device, dtype);
    linear.bias = move_tensor(linear.bias, device, dtype);
}

void move_layer_norm_to(LayerNormParams& norm, torch::Device device, torch::ScalarType dtype) {
    norm.gamma = move_tensor(norm.gamma, device, dtype);
    norm.beta = move_tensor(norm.beta, device, dtype);
}

bool has(const WeightMap& weights, std::string_view name) {
    return weights.find(std::string{name}) != weights.end();
}

torch::Tensor require(const WeightMap& weights, std::string_view name) {
    const auto it = weights.find(std::string{name});
    if (it == weights.end()) {
        fail("missing weight: " + std::string{name});
    }
    check_param(it->second, name);
    return as_float_contiguous(it->second);
}

torch::Tensor as_float_contiguous(const torch::Tensor& tensor) {
    return tensor.to(torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU)).contiguous();
}

Conv1dParams make_conv1d(const WeightMap& weights,
                         std::string_view prefix,
                         int64_t padding,
                         int64_t stride,
                         int64_t dilation,
                         int64_t groups) {
    Conv1dParams out;
    out.weight = require(weights, join(prefix, ".weight"));
    if (out.weight.dim() != 3) {
        fail("conv1d weight must be 3-D: " + std::string{prefix});
    }
    const auto bias_name = join(prefix, ".bias");
    if (has(weights, bias_name)) {
        out.bias = require(weights, bias_name);
    }
    out.stride = stride;
    out.padding = padding;
    out.dilation = dilation;
    out.groups = groups;
    return out;
}

ConvTranspose1dParams make_conv_transpose1d(const WeightMap& weights,
                                            std::string_view prefix,
                                            int64_t padding,
                                            int64_t stride) {
    ConvTranspose1dParams out;
    out.weight = require(weights, join(prefix, ".weight"));
    if (out.weight.dim() != 3) {
        fail("conv_transpose1d weight must be 3-D: " + std::string{prefix});
    }
    const auto bias_name = join(prefix, ".bias");
    if (has(weights, bias_name)) {
        out.bias = require(weights, bias_name);
    }
    out.stride = stride;
    out.padding = padding;
    return out;
}

LinearParams make_linear(const WeightMap& weights, std::string_view prefix) {
    LinearParams out;
    out.weight = require(weights, join(prefix, ".weight"));
    if (out.weight.dim() != 2) {
        fail("linear weight must be 2-D: " + std::string{prefix});
    }
    const auto bias_name = join(prefix, ".bias");
    if (has(weights, bias_name)) {
        out.bias = require(weights, bias_name);
    }
    return out;
}

LayerNormParams make_layer_norm(const WeightMap& weights, std::string_view prefix) {
    LayerNormParams out;
    out.gamma = require(weights, join(prefix, ".gamma"));
    out.beta = require(weights, join(prefix, ".beta"));
    return out;
}

torch::Tensor conv1d_forward(const torch::Tensor& x, const Conv1dParams& conv) {
    return torch::conv1d(x, conv.weight, conv.bias, {conv.stride}, {conv.padding}, {conv.dilation},
                         conv.groups);
}

torch::Tensor conv_transpose1d_forward(const torch::Tensor& x, const ConvTranspose1dParams& conv) {
    return torch::conv_transpose1d(x, conv.weight, conv.bias, {conv.stride}, {conv.padding}, {0}, 1,
                                   {1});
}

torch::Tensor linear_forward(const torch::Tensor& x, const LinearParams& params) {
    return torch::linear(x, params.weight, params.bias);
}

torch::Tensor embedding_forward(const torch::Tensor& weight, const torch::Tensor& indices) {
    return torch::embedding(weight, indices);
}

torch::Tensor layer_norm_forward(const torch::Tensor& x, const LayerNormParams& params, double eps) {
    const auto channels = params.gamma.size(0);
    auto transposed = x.transpose(1, -1);  // [b, T, C]
    transposed = torch::layer_norm(transposed, {channels}, params.gamma, params.beta, eps);
    return transposed.transpose(1, -1);
}

torch::Tensor sequence_mask(const torch::Tensor& lengths, int64_t max_length) {
    auto positions = torch::arange(max_length, lengths.options());
    return positions.unsqueeze(0) < lengths.unsqueeze(1);
}

torch::Tensor pad_dim(const torch::Tensor& x, int64_t dim, int64_t before, int64_t after) {
    if (before <= 0 && after <= 0) {
        return x;
    }
    auto sizes = x.sizes().vec();
    std::vector<torch::Tensor> parts;
    parts.reserve(3);
    if (before > 0) {
        sizes[dim] = before;
        parts.push_back(torch::zeros(sizes, x.options()));
    }
    parts.push_back(x);
    if (after > 0) {
        sizes[dim] = after;
        parts.push_back(torch::zeros(sizes, x.options()));
    }
    return parts.size() == 1 ? parts.front() : torch::cat(parts, dim);
}

torch::Tensor pad_last_dim(const torch::Tensor& x, int64_t before, int64_t after) {
    return pad_dim(x, x.dim() - 1, before, after);
}

torch::Tensor interpolate_linear(const torch::Tensor& x, int64_t size) {
    // fp16 的 upsample_linear1d 支持面窄、且插值系数运算在 half 下舍入更明显：
    // 统一在 float32 里插值再 cast 回原 dtype（hann 窗口/对齐路径用，属于精度敏感小算子）。
    const auto input_dtype = x.scalar_type();
    const bool upcast = input_dtype != torch::kFloat32;
    const torch::Tensor work = upcast ? x.to(torch::kFloat32) : x;
    namespace F = torch::nn::functional;
    auto output = F::interpolate(work, F::InterpolateFuncOptions()
                                           .size(std::vector<int64_t>{size})
                                           .mode(torch::kLinear));
    return upcast ? output.to(input_dtype) : output;
}

torch::Tensor upsample_nearest(const torch::Tensor& x, int64_t scale) {
    namespace F = torch::nn::functional;
    return F::interpolate(x, F::InterpolateFuncOptions()
                                 .scale_factor(std::vector<double>{static_cast<double>(scale)})
                                 .mode(torch::kNearest));
}

}  // namespace rvc::models::detail::netg
} // extern "C++"
