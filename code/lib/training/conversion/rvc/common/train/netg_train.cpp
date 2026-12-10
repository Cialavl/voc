#include "netg_train.hpp"

#include "models/detail/netg/common.hpp"
#include "models/detail/netg/flow.hpp"
#include "models/detail/netg/generator.hpp"
#include "models/detail/netg/text_encoder.hpp"
#include "rvc/models/synthesizer_config.hpp"
#include "rvc/models/weight_utils.hpp"

#include <torch/nn/functional.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace rvc::train {
namespace {

using rvc::models::SynthesizerConfig;
using rvc::models::detail::netg::WeightMap;
using rvc::models::detail::netg::Conv1dParams;
using rvc::models::detail::netg::ConvTranspose1dParams;
using rvc::models::detail::netg::EncoderLayerParams;
using rvc::models::detail::netg::FfnParams;
using rvc::models::detail::netg::LayerNormParams;
using rvc::models::detail::netg::LinearParams;
using rvc::models::detail::netg::ResBlock1Params;
using rvc::models::detail::netg::ResidualCouplingLayerParams;
using rvc::models::detail::netg::WnParams;

// ---- 与推理实现共享的数值常量（见 infer/module/modules.py + attentions.py）----
constexpr double kLreluSlope = 0.1;
constexpr double kFinalLreluSlope = 0.01;  // F.leaky_relu(x) 默认 negative_slope
constexpr float kZpNoiseScale = 0.66666f;
constexpr float kSineAmp = 0.1f;
constexpr float kNoiseStd = 0.003f;
constexpr int64_t kVoicedThreshold = 0;
constexpr int64_t kFlowKernelSize = 5;
constexpr int64_t kFlowDilationRate = 1;
constexpr int64_t kFlowLayers = 3;
constexpr int64_t kFlowCount = 4;

[[noreturn]] void fail(std::string message) {
    throw std::runtime_error("net_g train: " + std::move(message));
}

std::string join(std::string_view prefix, std::string_view suffix) {
    std::string out{prefix};
    out += suffix;
    return out;
}

// ============================================================================
// 参数读取（参数表已在目标 device/float32 上；这里不做 CPU 中转）
// ============================================================================

bool has_param(const WeightMap& weights, std::string_view name) {
    return weights.find(std::string{name}) != weights.end();
}

torch::Tensor require_param(const WeightMap& weights, std::string_view name) {
    const auto it = weights.find(std::string{name});
    if (it == weights.end()) {
        fail("缺少权重：" + std::string{name});
    }
    torch::Tensor tensor = it->second;
    if (!tensor.defined()) {
        fail("权重未定义：" + std::string{name});
    }
    if (tensor.scalar_type() != torch::kFloat32) {
        fail("权重不是 float32：" + std::string{name});
    }
    return tensor;
}

Conv1dParams load_conv1d(const WeightMap& weights,
                         std::string_view prefix,
                         int64_t padding,
                         int64_t stride = 1,
                         int64_t dilation = 1,
                         int64_t groups = 1) {
    Conv1dParams params;
    params.weight = require_param(weights, join(prefix, ".weight"));
    if (params.weight.dim() != 3) {
        fail("conv1d 权重需要 3 维：" + std::string{prefix});
    }
    if (has_param(weights, join(prefix, ".bias"))) {
        params.bias = require_param(weights, join(prefix, ".bias"));
    }
    params.padding = padding;
    params.stride = stride;
    params.dilation = dilation;
    params.groups = groups;
    return params;
}

ConvTranspose1dParams load_conv_transpose1d(const WeightMap& weights,
                                            std::string_view prefix,
                                            int64_t padding,
                                            int64_t stride) {
    ConvTranspose1dParams params;
    params.weight = require_param(weights, join(prefix, ".weight"));
    if (params.weight.dim() != 3) {
        fail("conv_transpose1d 权重需要 3 维：" + std::string{prefix});
    }
    if (has_param(weights, join(prefix, ".bias"))) {
        params.bias = require_param(weights, join(prefix, ".bias"));
    }
    params.padding = padding;
    params.stride = stride;
    return params;
}

LinearParams load_linear(const WeightMap& weights, std::string_view prefix) {
    LinearParams params;
    params.weight = require_param(weights, join(prefix, ".weight"));
    if (params.weight.dim() != 2) {
        fail("linear 权重需要 2 维：" + std::string{prefix});
    }
    if (has_param(weights, join(prefix, ".bias"))) {
        params.bias = require_param(weights, join(prefix, ".bias"));
    }
    return params;
}

LayerNormParams load_layer_norm(const WeightMap& weights, std::string_view prefix) {
    LayerNormParams params;
    params.gamma = require_param(weights, join(prefix, ".gamma"));
    params.beta = require_param(weights, join(prefix, ".beta"));
    return params;
}

// ============================================================================
// 训练侧参数容器（所有权 + 可训练性都在 NetG 手里）
// ============================================================================

struct TextEncoderParams {
    LinearParams emb_phone;
    std::optional<torch::Tensor> emb_pitch;
    std::vector<EncoderLayerParams> layers;
    Conv1dParams proj;
    int64_t hidden_channels = 0;
    int64_t out_channels = 0;
};

struct FlowParams {
    std::vector<ResidualCouplingLayerParams> flows;
};

struct GeneratorParams {
    bool nsf = true;
    int64_t num_kernels = 0;
    int64_t num_upsamples = 0;
    int64_t upp = 1;
    int64_t sampling_rate = 0;
    Conv1dParams conv_pre;
    Conv1dParams cond;
    std::vector<ConvTranspose1dParams> ups;
    std::vector<Conv1dParams> noise_convs;
    std::vector<ResBlock1Params> resblocks;
    Conv1dParams conv_post;
    LinearParams l_linear;
};

TextEncoderParams load_text_encoder(const WeightMap& weights, const SynthesizerConfig& config) {
    TextEncoderParams encoder;
    encoder.hidden_channels = config.hidden_channels;
    encoder.out_channels = config.inter_channels;
    encoder.emb_phone = load_linear(weights, "enc_p.emb_phone");
    if (config.if_f0 != 0) {
        encoder.emb_pitch = require_param(weights, "enc_p.emb_pitch.weight");
    }
    const int64_t n_layers = config.n_layers;
    encoder.layers.reserve(static_cast<std::size_t>(n_layers));
    for (int64_t index = 0; index < n_layers; ++index) {
        const std::string attn_prefix = "enc_p.encoder.attn_layers." + std::to_string(index);
        EncoderLayerParams layer;
        layer.attention.conv_q = load_conv1d(weights, attn_prefix + ".conv_q", 0);
        layer.attention.conv_k = load_conv1d(weights, attn_prefix + ".conv_k", 0);
        layer.attention.conv_v = load_conv1d(weights, attn_prefix + ".conv_v", 0);
        layer.attention.conv_o = load_conv1d(weights, attn_prefix + ".conv_o", 0);
        layer.attention.emb_rel_k = require_param(weights, attn_prefix + ".emb_rel_k");
        layer.attention.emb_rel_v = require_param(weights, attn_prefix + ".emb_rel_v");
        if (config.n_heads <= 0 || config.hidden_channels % config.n_heads != 0) {
            fail("hidden_channels 必须能被 n_heads 整除");
        }
        layer.attention.n_heads = config.n_heads;
        layer.attention.k_channels = config.hidden_channels / config.n_heads;
        const std::string encoder_prefix = "enc_p.encoder.";
        layer.norm_1 =
            load_layer_norm(weights, encoder_prefix + "norm_layers_1." + std::to_string(index));
        layer.norm_2 =
            load_layer_norm(weights, encoder_prefix + "norm_layers_2." + std::to_string(index));
        const std::string ffn_prefix = encoder_prefix + "ffn_layers." + std::to_string(index);
        layer.ffn.conv_1 = load_conv1d(weights, ffn_prefix + ".conv_1", 0);
        layer.ffn.conv_2 = load_conv1d(weights, ffn_prefix + ".conv_2", 0);
        layer.ffn.kernel_size = layer.ffn.conv_1.kernel_size();
        if (layer.ffn.conv_2.kernel_size() != layer.ffn.kernel_size) {
            fail("FFN conv_1/conv_2 卷积核大小不一致");
        }
        encoder.layers.push_back(std::move(layer));
    }
    encoder.proj = load_conv1d(weights, "enc_p.proj", 0);
    if (encoder.proj.out_channels() != 2 * encoder.out_channels) {
        fail("enc_p.proj 的输出通道数不是 2*inter_channels");
    }
    return encoder;
}

WnParams load_wn(const WeightMap& weights, const std::string& prefix, int64_t hidden_channels) {
    WnParams wn;
    wn.hidden_channels = hidden_channels;
    wn.cond_layer = load_conv1d(weights, prefix + ".cond_layer", 0);
    wn.in_layers.reserve(static_cast<std::size_t>(kFlowLayers));
    wn.res_skip_layers.reserve(static_cast<std::size_t>(kFlowLayers));
    for (int64_t index = 0; index < kFlowLayers; ++index) {
        const int64_t dilation = static_cast<int64_t>(
            std::pow(static_cast<double>(kFlowDilationRate), static_cast<double>(index)));
        const int64_t padding = (kFlowKernelSize * dilation - dilation) / 2;
        wn.in_layers.push_back(load_conv1d(
            weights, prefix + ".in_layers." + std::to_string(index), padding, 1, dilation));
        wn.res_skip_layers.push_back(
            load_conv1d(weights, prefix + ".res_skip_layers." + std::to_string(index), 0));
    }
    return wn;
}

FlowParams load_flow(const WeightMap& weights, const SynthesizerConfig& config) {
    FlowParams flow;
    flow.flows.reserve(static_cast<std::size_t>(kFlowCount));
    for (int64_t index = 0; index < kFlowCount; ++index) {
        const std::string prefix = "flow.flows." + std::to_string(index * 2);
        ResidualCouplingLayerParams layer;
        layer.channels = config.inter_channels;
        layer.half_channels = config.inter_channels / 2;
        layer.pre = load_conv1d(weights, prefix + ".pre", 0);
        layer.post = load_conv1d(weights, prefix + ".post", 0);
        layer.wn = load_wn(weights, prefix + ".enc", config.hidden_channels);
        flow.flows.push_back(std::move(layer));
    }
    return flow;
}

GeneratorParams load_generator(const WeightMap& weights, const SynthesizerConfig& config) {
    GeneratorParams generator;
    generator.nsf = config.if_f0 != 0;
    generator.num_kernels = static_cast<int64_t>(config.resblock_kernel_sizes.size());
    generator.num_upsamples = static_cast<int64_t>(config.upsample_rates.size());
    generator.sampling_rate = config.sr;
    generator.upp = 1;
    for (const int64_t rate : config.upsample_rates) {
        generator.upp *= rate;
    }
    if (config.resblock != "1") {
        fail("只支持 ResBlock1（config.resblock != \"1\"）");
    }
    if (config.upsample_rates.size() != config.upsample_kernel_sizes.size()) {
        fail("upsample_rates / upsample_kernel_sizes 长度不一致");
    }
    generator.conv_pre = load_conv1d(weights, "dec.conv_pre", 3);
    if (has_param(weights, "dec.cond.weight")) {
        generator.cond = load_conv1d(weights, "dec.cond", 0);
    }
    generator.ups.reserve(config.upsample_rates.size());
    for (std::size_t index = 0; index < config.upsample_rates.size(); ++index) {
        const int64_t stride = config.upsample_rates[index];
        const int64_t kernel = config.upsample_kernel_sizes[index];
        const int64_t padding = (kernel - stride) / 2;
        generator.ups.push_back(load_conv_transpose1d(
            weights, "dec.ups." + std::to_string(index), padding, stride));
    }
    if (generator.nsf) {
        generator.noise_convs.reserve(static_cast<std::size_t>(generator.num_upsamples));
        for (int64_t index = 0; index < generator.num_upsamples; ++index) {
            int64_t stride_f0 = 1;
            for (int64_t next = index + 1; next < generator.num_upsamples; ++next) {
                stride_f0 *= config.upsample_rates[static_cast<std::size_t>(next)];
            }
            int64_t kernel = 1;
            int64_t stride = 1;
            int64_t padding = 0;
            if (index + 1 < generator.num_upsamples) {
                kernel = stride_f0 * 2;
                stride = stride_f0;
                padding = stride_f0 / 2;
            }
            auto conv = load_conv1d(
                weights, "dec.noise_convs." + std::to_string(index), padding, stride);
            if (conv.kernel_size() != kernel) {
                fail("noise_convs 卷积核大小不符");
            }
            generator.noise_convs.push_back(std::move(conv));
        }
    }
    generator.resblocks.reserve(
        static_cast<std::size_t>(generator.num_upsamples * generator.num_kernels));
    for (int64_t i = 0; i < generator.num_upsamples; ++i) {
        for (int64_t j = 0; j < generator.num_kernels; ++j) {
            const std::string prefix =
                "dec.resblocks." + std::to_string(i * generator.num_kernels + j);
            const int64_t kernel = config.resblock_kernel_sizes[static_cast<std::size_t>(j)];
            if (config.resblock_dilation_sizes[static_cast<std::size_t>(j)].size() != 3) {
                fail("resblock_dilation_sizes 每个 kernel 需要 3 个 dilation");
            }
            ResBlock1Params block;
            for (std::size_t m = 0; m < 3; ++m) {
                const int64_t dilation =
                    config.resblock_dilation_sizes[static_cast<std::size_t>(j)][m];
                const int64_t padding1 = (kernel * dilation - dilation) / 2;
                const int64_t padding2 = (kernel - 1) / 2;
                block.convs1[m] = load_conv1d(
                    weights, prefix + ".convs1." + std::to_string(m), padding1, 1, dilation);
                block.convs2[m] =
                    load_conv1d(weights, prefix + ".convs2." + std::to_string(m), padding2);
            }
            generator.resblocks.push_back(std::move(block));
        }
    }
    generator.conv_post = load_conv1d(weights, "dec.conv_post", 3);
    if (generator.nsf) {
        generator.l_linear = load_linear(weights, "dec.m_source.l_linear");
    }
    return generator;
}

// ============================================================================
// 前向实现（与 src/models/detail/netg 的推理实现逐行一致）
// ============================================================================

/// attentions.py::FFN.forward（_same_padding + ReLU；两次 padding 前都乘 x_mask）
torch::Tensor ffn_forward(const FfnParams& params,
                          const torch::Tensor& x,
                          const torch::Tensor& x_mask) {
    auto inner = x * x_mask;
    if (params.kernel_size != 1) {
        const int64_t pad_left = (params.kernel_size - 1) / 2;
        const int64_t pad_right = params.kernel_size / 2;
        inner = rvc::models::detail::netg::pad_dim(inner, 2, pad_left, pad_right);
    }
    inner = rvc::models::detail::netg::conv1d_forward(inner, params.conv_1);
    inner = torch::relu(inner);
    inner = inner * x_mask;
    if (params.kernel_size != 1) {
        const int64_t pad_left = (params.kernel_size - 1) / 2;
        const int64_t pad_right = params.kernel_size / 2;
        inner = rvc::models::detail::netg::pad_dim(inner, 2, pad_left, pad_right);
    }
    inner = rvc::models::detail::netg::conv1d_forward(inner, params.conv_2);
    return inner * x_mask;
}

/// attentions.py::Encoder.forward
torch::Tensor encoder_forward(const std::vector<EncoderLayerParams>& layers,
                              torch::Tensor x,
                              const torch::Tensor& x_mask) {
    auto attn_mask = x_mask.unsqueeze(2) * x_mask.unsqueeze(-1);  // [b, 1, T, T]
    x = x * x_mask;
    for (const auto& layer : layers) {
        auto y = rvc::models::detail::netg::multi_head_attention_forward(layer.attention, x,
                                                                         attn_mask);
        x = rvc::models::detail::netg::layer_norm_forward(x + y, layer.norm_1);
        y = ffn_forward(layer.ffn, x, x_mask);
        x = rvc::models::detail::netg::layer_norm_forward(x + y, layer.norm_2);
    }
    return x * x_mask;
}

/// infer/module/models.py::TextEncoder.forward（skip_head 恒为 None）
torch::Tensor text_encoder_forward(const TextEncoderParams& params,
                                   const torch::Tensor& phone,
                                   const std::optional<torch::Tensor>& pitch,
                                   const torch::Tensor& lengths) {
    auto x = rvc::models::detail::netg::linear_forward(phone, params.emb_phone);
    if (pitch.has_value()) {
        if (!params.emb_pitch.has_value()) {
            fail("模型没有 enc_p.emb_pitch，但前向传入了 pitch");
        }
        x = x + rvc::models::detail::netg::embedding_forward(*params.emb_pitch, *pitch);
    }
    x = x * static_cast<float>(std::sqrt(static_cast<double>(params.hidden_channels)));
    x = torch::leaky_relu(x, kLreluSlope);
    x = x.transpose(1, 2);  // [b, h, t]

    const int64_t length = x.size(2);
    auto x_mask = rvc::models::detail::netg::sequence_mask(lengths, length)
                      .unsqueeze(1)
                      .to(x.dtype());
    x = encoder_forward(params.layers, x * x_mask, x_mask);
    auto stats = rvc::models::detail::netg::conv1d_forward(x, params.proj) * x_mask;
    return stats;  // 调用方按 out_channels 切成 m / logs
}

/// modules.py::ResidualCouplingLayer.forward(reverse=True)
torch::Tensor residual_coupling_reverse(const ResidualCouplingLayerParams& params,
                                        const torch::Tensor& x,
                                        const torch::Tensor& x_mask,
                                        const std::optional<torch::Tensor>& g) {
    auto x0 = x.slice(1, 0, params.half_channels);
    auto x1 = x.slice(1, params.half_channels, params.channels);
    auto h = rvc::models::detail::netg::conv1d_forward(x0, params.pre) * x_mask;
    h = rvc::models::detail::netg::wn_forward(params.wn, h, x_mask, g);
    auto stats = rvc::models::detail::netg::conv1d_forward(h, params.post) * x_mask;
    // mean_only=True：logs 恒为 0 → exp(-logs) == 1（精确恒等）
    x1 = (x1 - stats) * x_mask;
    return torch::cat({x0, x1}, 1);
}

/// modules.py::ResidualCouplingLayer.forward(reverse=False)（mean_only=True）
torch::Tensor residual_coupling_forward(const ResidualCouplingLayerParams& params,
                                        const torch::Tensor& x,
                                        const torch::Tensor& x_mask,
                                        const std::optional<torch::Tensor>& g) {
    auto x0 = x.slice(1, 0, params.half_channels);
    auto x1 = x.slice(1, params.half_channels, params.channels);
    auto h = rvc::models::detail::netg::conv1d_forward(x0, params.pre) * x_mask;
    h = rvc::models::detail::netg::wn_forward(params.wn, h, x_mask, g);
    auto mean = rvc::models::detail::netg::conv1d_forward(h, params.post) * x_mask;
    // mean_only=True：x1 = mean + x1 * exp(0) * x_mask
    auto x1_out = mean + x1 * x_mask;
    return torch::cat({x0, x1_out}, 1);
}

/// infer/module/models.py::ResidualCouplingBlock.forward(reverse=False)：z → z_p
torch::Tensor apply_flow_forward(const FlowParams& params,
                                 const torch::Tensor& x,
                                 const torch::Tensor& x_mask,
                                 const std::optional<torch::Tensor>& g) {
    torch::Tensor current = x;
    for (const auto& flow : params.flows) {
        current = residual_coupling_forward(flow, current, x_mask, g);
        current = torch::flip(current, {1});
    }
    return current;
}

/// infer/module/models.py::ResidualCouplingBlock.forward(reverse=True)：z_p → z
torch::Tensor apply_flow_reverse(const FlowParams& params,
                                 const torch::Tensor& x,
                                 const torch::Tensor& x_mask,
                                 const std::optional<torch::Tensor>& g) {
    torch::Tensor current = x;
    for (auto it = params.flows.rbegin(); it != params.flows.rend(); ++it) {
        current = torch::flip(current, {1});
        current = residual_coupling_reverse(*it, current, x_mask, g);
    }
    return current;
}

/// modules.py::ResBlock1.forward（x_mask 恒为 None）
torch::Tensor resblock1_forward(const ResBlock1Params& params, torch::Tensor x) {
    for (std::size_t index = 0; index < params.convs1.size(); ++index) {
        auto xt = torch::leaky_relu(x, kLreluSlope);
        xt = rvc::models::detail::netg::conv1d_forward(xt, params.convs1[index]);
        xt = torch::leaky_relu(xt, kLreluSlope);
        xt = rvc::models::detail::netg::conv1d_forward(xt, params.convs2[index]);
        x = xt + x;
    }
    return x;
}

/// infer/module/models.py::SineGen._f02uv
torch::Tensor f02uv(const torch::Tensor& f0) {
    auto uv = torch::ones_like(f0);
    return uv * (f0 > kVoicedThreshold).to(f0.dtype());
}

/// infer/module/models.py::SineGen._f02sine（harmonic_num=0 → dim=1，rand_ini 恒为 0）
torch::Tensor f02sine(const torch::Tensor& f0, int64_t upp, int64_t sampling_rate) {
    const int64_t batch = f0.size(0);
    const int64_t frames = f0.size(1);
    const auto phase = torch::arange(1, upp + 1, f0.options());
    auto rad = f0 / static_cast<double>(sampling_rate) * phase;
    auto rad2 = torch::fmod(rad.slice(2, upp - 1, upp) + 0.5, 1.0) - 0.5;
    auto rad_acc = torch::fmod(rad2.cumsum(1), 1.0).to(f0.dtype());
    auto shifted = torch::cat(
        {torch::zeros({batch, 1, 1}, f0.options()), rad_acc.slice(1, 0, frames - 1)}, 1);
    rad = rad + shifted;
    rad = rad.reshape({batch, -1, 1});
    const int64_t harmonic_num = 0;
    const int64_t dim = harmonic_num + 1;
    const auto harmonic = torch::arange(1, dim + 1, f0.options()).reshape({1, 1, dim});
    rad = rad * harmonic;
    constexpr float kTwoPi = 6.283185307179586f;
    return torch::sin(rad * kTwoPi);
}

/// infer/module/models.py::SineGen.forward（训练侧固定 float32；source_noise 可注入）
torch::Tensor sine_gen(const torch::Tensor& f0_input,
                       int64_t upp,
                       int64_t sampling_rate,
                       const torch::Tensor& source_noise) {
    auto f0 = f0_input.to(torch::kFloat32).unsqueeze(1).transpose(1, 2);  // [b, T, 1]
    auto sine_waves = f02sine(f0, upp, sampling_rate) * kSineAmp;

    auto uv = f02uv(f0);
    uv = rvc::models::detail::netg::upsample_nearest(uv.transpose(2, 1), upp).transpose(2, 1);

    const auto noise_amp = uv * kNoiseStd + (torch::ones_like(uv) - uv) * kSineAmp / 3.0f;
    torch::Tensor randn;
    if (source_noise.defined()) {
        if (source_noise.sizes() != sine_waves.sizes()) {
            fail("SineGen source_noise 形状不符（期望 [B, T*upp, 1]）");
        }
        randn = source_noise.to(torch::kFloat32);
    } else {
        randn = torch::randn_like(sine_waves);
    }
    const auto noise = noise_amp * randn;
    return sine_waves * uv + noise;
}

/// infer/module/models.py::GeneratorNSF / Generator.forward（n_res 恒为 None）
torch::Tensor generator_forward(const GeneratorParams& params,
                                const torch::Tensor& x,
                                const std::optional<torch::Tensor>& f0,
                                const std::optional<torch::Tensor>& g,
                                const torch::Tensor& source_noise) {
    torch::Tensor har_source;
    if (params.nsf) {
        if (!f0.has_value()) {
            fail("NSF 生成器需要 f0（pitchf）");
        }
        auto sine_waves = sine_gen(*f0, params.upp, params.sampling_rate, source_noise);
        sine_waves =
            torch::tanh(rvc::models::detail::netg::linear_forward(sine_waves, params.l_linear));
        har_source = sine_waves.transpose(1, 2);  // [b, 1, T*upp]
    }

    auto y = rvc::models::detail::netg::conv1d_forward(x, params.conv_pre);
    if (g.has_value() && params.cond.weight.defined()) {
        y = y + rvc::models::detail::netg::conv1d_forward(*g, params.cond);
    }
    for (int64_t i = 0; i < params.num_upsamples; ++i) {
        y = torch::leaky_relu(y, kLreluSlope);
        y = rvc::models::detail::netg::conv_transpose1d_forward(y, params.ups[static_cast<std::size_t>(i)]);
        if (params.nsf) {
            y = y + rvc::models::detail::netg::conv1d_forward(
                        har_source, params.noise_convs[static_cast<std::size_t>(i)]);
        }
        torch::Tensor xs;
        for (int64_t j = 0; j < params.num_kernels; ++j) {
            const auto& block =
                params.resblocks[static_cast<std::size_t>(i * params.num_kernels + j)];
            const auto current = resblock1_forward(block, y);
            if (!xs.defined()) {
                xs = current;
            } else {
                xs = xs + current;
            }
        }
        y = xs / params.num_kernels;
    }
    y = torch::leaky_relu(y, kFinalLreluSlope);
    y = rvc::models::detail::netg::conv1d_forward(y, params.conv_post);
    return torch::tanh(y);
}

// ============================================================================
// 参数去重收集
// ============================================================================

/// 参数去重收集（同一 TensorImpl 只保留一次）。
class Collector {
 public:
    void add(const torch::Tensor& tensor) {
        if (!tensor.defined()) {
            return;
        }
        if (seen_.insert(tensor.unsafeGetTensorImpl()).second) {
            tensors_.push_back(tensor);
        }
    }
    std::vector<torch::Tensor> take() { return std::move(tensors_); }

 private:
    std::vector<torch::Tensor> tensors_;
    std::unordered_set<const at::TensorImpl*> seen_;
};

bool ends_with(std::string_view text, std::string_view suffix) {
    return text.size() >= suffix.size() &&
           text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0;
}

/// 训练侧 weight_norm 折叠（保留 autograd）。
///
/// 表达式与 rvc::models::fold_weight_norm 逐位一致：w = v * (g / ||v||_2)，
/// 范数沿 dim 0 以外的所有维度、keepdim=true；兼容旧的 1 维 g。
/// 检查点的 g/v 折叠结果与推理 load 时折叠的结果相同，因此对齐测试不受影响；
/// 训练时梯度会通过该表达式回传到 weight_g / weight_v。
WeightMap fold_trainables(const WeightMap& raw) {
    WeightMap folded = raw;
    std::vector<std::string> g_keys;
    g_keys.reserve(folded.size() / 2);
    for (const auto& [name, tensor] : folded) {
        (void)tensor;
        if (ends_with(name, "weight_g")) {
            g_keys.push_back(name);
        }
    }
    for (const auto& g_key : g_keys) {
        constexpr std::string_view kG = "weight_g";
        constexpr std::string_view kV = "weight_v";
        const std::string base = g_key.substr(0, g_key.size() - kG.size());
        const std::string v_key = base + std::string{kV};
        const auto v_it = folded.find(v_key);
        if (v_it == folded.end()) {
            fail("weight_g 缺少对应的 weight_v：" + g_key);
        }
        const auto g = folded.at(g_key);
        const auto v = v_it->second;
        const int64_t rank = v.dim();
        std::vector<int64_t> dims;
        dims.reserve(static_cast<std::size_t>(rank));
        for (int64_t d = 1; d < rank; ++d) {
            dims.push_back(d);
        }
        auto norm = v.norm(2.0, dims, /*keepdim=*/true);
        torch::Tensor g_broadcast = g;
        if (g.dim() != rank) {
            std::vector<int64_t> shape(static_cast<std::size_t>(rank), 1);
            shape[0] = g.numel();
            g_broadcast = g.reshape(shape);
        }
        folded[base + "weight"] = v * (g_broadcast / norm);
        folded.erase(g_key);
        folded.erase(v_key);
    }
    return folded;
}

/// 生成训练参数表：保持检查点原始 schema（weight_g/weight_v/weight/bias/gamma/beta），
/// 全部搬到 device、转 float32、置 requires_grad=true。
std::expected<WeightMap, std::string> prepare_trainables(const rvc::io::Checkpoint& checkpoint,
                                                         torch::Device device) {
    const WeightMap& raw = checkpoint.weight;
    if (raw.empty()) {
        return std::unexpected("检查点 weight 为空");
    }
    WeightMap params;
    params.reserve(raw.size());
    for (const auto& [name, tensor] : raw) {
        if (!tensor.defined()) {
            return std::unexpected("检查点权重未定义：" + name);
        }
        if (!tensor.is_floating_point()) {
            return std::unexpected("检查点权重不是浮点：" + name);
        }
        if (ends_with(name, "weight_g") &&
            raw.find(name.substr(0, name.size() - 8) + "weight_v") == raw.end()) {
            return std::unexpected("weight_g 缺少对应的 weight_v：" + name);
        }
        if (ends_with(name, "weight_v") &&
            raw.find(name.substr(0, name.size() - 8) + "weight_g") == raw.end()) {
            return std::unexpected("weight_v 缺少对应的 weight_g：" + name);
        }
        // clone：训练参数独占存储（不与检查点的 zip 缓冲共享），且是叶子张量。
        auto param = tensor.detach().to(torch::kFloat32).contiguous().clone().to(device);
        param.set_requires_grad(true);
        params.emplace(name, param);
    }
    return params;
}

}  // namespace

// ============================================================================
// NetG
// ============================================================================

struct NetG::Impl {
    torch::Device device = torch::kCPU;
    SynthesizerConfig config;
    /// 可训练参数：保持检查点原始 schema（weight_g/weight_v/weight/bias/gamma/beta）。
    WeightMap weights;
    /// 去重后的可训练参数（= weights 的全部值）。
    std::vector<torch::Tensor> params;
    bool training = false;

    Output forward(const torch::Tensor& phone,
                   const torch::Tensor& phone_lengths,
                   const torch::Tensor& pitch,
                   const torch::Tensor& pitchf,
                   const torch::Tensor& sid,
                   const torch::Tensor& noise,
                   const torch::Tensor& source_noise) const;

    torch::Tensor speaker_embedding(const torch::Tensor& sid) const;

    Prior prior(const torch::Tensor& phone,
                const torch::Tensor& phone_lengths,
                const torch::Tensor& pitch) const;

    torch::Tensor flow_forward(const torch::Tensor& z,
                               const torch::Tensor& y_mask,
                               const torch::Tensor& g) const;

    torch::Tensor flow_reverse(const torch::Tensor& z_p,
                               const torch::Tensor& x_mask,
                               const torch::Tensor& g) const;

    torch::Tensor dec(const torch::Tensor& z,
                      const torch::Tensor& pitchf,
                      const torch::Tensor& g,
                      const torch::Tensor& source_noise) const;
};

torch::Tensor NetG::Impl::speaker_embedding(const torch::Tensor& sid) const {
    const auto emb_g = require_param(weights, "emb_g.weight");
    auto ids = sid.detach().to(device).to(torch::kLong).reshape({-1});
    TORCH_CHECK(ids.numel() > 0, "NetG::speaker_embedding: sid 不能为空");
    auto embedding = rvc::models::detail::netg::embedding_forward(emb_g, ids);
    return embedding.unsqueeze(-1);  // [B, gin_channels, 1]
}

std::expected<int64_t, std::string> NetG::resize_speaker_embedding(int64_t n_spk) {
    if (impl_ == nullptr) {
        return std::unexpected("NetG::resize_speaker_embedding called on a moved-from model");
    }
    if (n_spk < 1) {
        return std::unexpected("说话人数必须 >= 1");
    }
    auto& weights = impl_->weights;
    const auto found = weights.find("emb_g.weight");
    if (found == weights.end()) {
        return std::unexpected("底模缺少 emb_g.weight（不是 RVC 生成器权重？）");
    }
    torch::Tensor& current = found->second;
    if (current.dim() != 2) {
        return std::unexpected("emb_g.weight 必须是 2 维 [n_spk, gin_channels]");
    }
    const int64_t old_rows = current.size(0);
    if (old_rows == n_spk) {
        return old_rows;
    }
    try {
        const torch::NoGradGuard no_grad;
        torch::Tensor resized =
            torch::empty({n_spk, current.size(1)}, current.options().requires_grad(true));
        const int64_t copy_rows = std::min(old_rows, n_spk);
        if (copy_rows > 0) {
            resized.narrow(0, 0, copy_rows).copy_(current.narrow(0, 0, copy_rows));
        }
        if (n_spk > old_rows) {
            // 新行 = 原最后一行（确定性初始化；不用随机数，保证续训/对拍可复现）。
            const auto tail = current.narrow(0, old_rows - 1, 1);
            for (int64_t row = old_rows; row < n_spk; ++row) {
                resized.narrow(0, row, 1).copy_(tail);
            }
        }
        current = resized;
        impl_->config.spk_embed_dim = n_spk;
        // 参数列表按名字排序重建（与 load() 的顺序一致，优化器状态才能按序号恢复）。
        Collector collector;
        std::vector<std::string> weight_names;
        weight_names.reserve(weights.size());
        for (const auto& [name, tensor] : weights) {
            (void)tensor;
            weight_names.push_back(name);
        }
        std::sort(weight_names.begin(), weight_names.end());
        for (const std::string& name : weight_names) {
            collector.add(weights.at(name));
        }
        impl_->params = collector.take();
        return old_rows;
    } catch (const std::exception& error) {
        return std::unexpected(std::string{"调整 emb_g 行数失败："} + error.what());
    }
}

int64_t NetG::speaker_count() const {
    if (impl_ == nullptr) {
        throw std::runtime_error("NetG::speaker_count called on a moved-from model");
    }
    const auto found = impl_->weights.find("emb_g.weight");
    return found == impl_->weights.end() ? 0 : found->second.size(0);
}

NetG::Prior NetG::Impl::prior(const torch::Tensor& phone,
                              const torch::Tensor& phone_lengths,
                              const torch::Tensor& pitch) const {
    TORCH_CHECK(phone.defined() && phone.dim() == 3, "NetG::prior: phone 需要 [B, T50, C]");
    // 训练分解 API：输入保留 autograd（不 detach），只做 device/dtype 搬迁。
    auto phone_local = phone.to(device).to(torch::kFloat32);
    const int64_t batch = phone_local.size(0);

    auto lengths = phone_lengths.detach().to(device).to(torch::kLong).reshape({-1});
    TORCH_CHECK(lengths.numel() == batch, "NetG::prior: phone_lengths 必须是 [B]");

    // 与 forward() 一致：50Hz 原始帧 ×2 最近邻插值到 100Hz
    auto feats = torch::nn::functional::interpolate(
                     phone_local.permute({0, 2, 1}),
                     torch::nn::functional::InterpolateFuncOptions()
                         .scale_factor(std::vector<double>{2.0})
                         .mode(torch::kNearest))
                     .permute({0, 2, 1});  // [B, T100, C]
    const int64_t length100 = feats.size(1);
    auto lengths100 = (lengths * 2).clamp_max(length100);

    std::optional<torch::Tensor> pitch_arg;
    if (config.if_f0 != 0) {
        TORCH_CHECK(pitch.defined() && pitch.dim() == 2,
                    "NetG::prior: f0 模型需要 pitch [B, T100]");
        auto pitch_local = pitch.detach().to(device).to(torch::kLong);
        TORCH_CHECK(pitch_local.size(0) == batch && pitch_local.size(1) == length100,
                    "NetG::prior: pitch 形状应为 [B, T100]（T100 = 2*T50）");
        pitch_arg = pitch_local;
    }

    const auto folded = fold_trainables(weights);
    const auto encoder = load_text_encoder(folded, config);
    const auto stats = text_encoder_forward(encoder, feats, pitch_arg, lengths100);
    const int64_t inter = encoder.out_channels;
    auto m_p = stats.slice(1, 0, inter);
    auto logs_p = stats.slice(1, inter, 2 * inter);
    auto x_mask = rvc::models::detail::netg::sequence_mask(lengths100, length100)
                      .unsqueeze(1)
                      .to(feats.dtype());
    return Prior{m_p, logs_p, x_mask};
}

static std::optional<torch::Tensor> g_arg_for(const rvc::models::SynthesizerConfig& config,
                                            const torch::Tensor& g,
                                            int64_t batch,
                                            torch::Device target,
                                            const char* where) {
    if (config.gin_channels <= 0) {
        return std::nullopt;
    }
    TORCH_CHECK(g.defined() && g.dim() == 3 && g.size(0) == batch &&
                    g.size(1) == config.gin_channels && g.size(2) == 1,
                std::string{where} + ": g 需要 [B, " + std::to_string(config.gin_channels) +
                    ", 1]");
    return g.to(target).to(torch::kFloat32);
}

torch::Tensor NetG::Impl::flow_forward(const torch::Tensor& z,
                                       const torch::Tensor& y_mask,
                                       const torch::Tensor& g) const {
    TORCH_CHECK(z.defined() && z.dim() == 3, "NetG::flow_forward: z 需要 [B, inter, T]");
    auto z_local = z.to(device).to(torch::kFloat32);
    const int64_t batch = z_local.size(0);
    const int64_t frames = z_local.size(2);
    TORCH_CHECK(y_mask.defined() && y_mask.dim() == 3 && y_mask.size(0) == batch &&
                    y_mask.size(1) == 1 && y_mask.size(2) == frames,
                "NetG::flow_forward: y_mask 需要 [B, 1, T]");
    auto mask_local = y_mask.to(device).to(torch::kFloat32);
    auto g_arg = g_arg_for(config, g, batch, device, "NetG::flow_forward");

    const auto folded = fold_trainables(weights);
    const auto flow_params = load_flow(folded, config);
    return apply_flow_forward(flow_params, z_local, mask_local, g_arg);
}

torch::Tensor NetG::Impl::flow_reverse(const torch::Tensor& z_p,
                                       const torch::Tensor& x_mask,
                                       const torch::Tensor& g) const {
    TORCH_CHECK(z_p.defined() && z_p.dim() == 3, "NetG::flow_reverse: z_p 需要 [B, inter, T]");
    auto z_local = z_p.to(device).to(torch::kFloat32);
    const int64_t batch = z_local.size(0);
    const int64_t frames = z_local.size(2);
    TORCH_CHECK(x_mask.defined() && x_mask.dim() == 3 && x_mask.size(0) == batch &&
                    x_mask.size(1) == 1 && x_mask.size(2) == frames,
                "NetG::flow_reverse: x_mask 需要 [B, 1, T]");
    auto mask_local = x_mask.to(device).to(torch::kFloat32);
    auto g_arg = g_arg_for(config, g, batch, device, "NetG::flow_reverse");

    const auto folded = fold_trainables(weights);
    const auto flow_params = load_flow(folded, config);
    return apply_flow_reverse(flow_params, z_local, mask_local, g_arg);
}

torch::Tensor NetG::Impl::dec(const torch::Tensor& z,
                              const torch::Tensor& pitchf,
                              const torch::Tensor& g,
                              const torch::Tensor& source_noise) const {
    TORCH_CHECK(z.defined() && z.dim() == 3, "NetG::dec: z 需要 [B, inter, T]");
    auto z_local = z.to(device).to(torch::kFloat32);
    const int64_t batch = z_local.size(0);
    const int64_t frames = z_local.size(2);
    auto g_arg = g_arg_for(config, g, batch, device, "NetG::dec");

    std::optional<torch::Tensor> f0_arg;
    if (config.if_f0 != 0) {
        TORCH_CHECK(pitchf.defined() && pitchf.dim() == 2 && pitchf.size(0) == batch &&
                        pitchf.size(1) == frames,
                    "NetG::dec: f0 模型需要 pitchf [B, T]（T 与 z 的帧数一致）");
        f0_arg = pitchf.to(device).to(torch::kFloat32);
    }

    torch::Tensor source_noise_local;
    if (source_noise.defined()) {
        source_noise_local = source_noise.to(device).to(torch::kFloat32);
    }

    const auto folded = fold_trainables(weights);
    const auto decoder = load_generator(folded, config);
    if (config.if_f0 != 0) {
        return generator_forward(decoder, z_local, f0_arg, g_arg, source_noise_local);
    }
    return generator_forward(decoder, z_local, std::nullopt, g_arg, source_noise_local);
}

NetG::Output NetG::Impl::forward(const torch::Tensor& phone,
                                 const torch::Tensor& phone_lengths,
                                 const torch::Tensor& pitch,
                                 const torch::Tensor& pitchf,
                                 const torch::Tensor& sid,
                                 const torch::Tensor& noise,
                                 const torch::Tensor& source_noise) const {
    TORCH_CHECK(phone.defined() && phone.dim() == 3,
                "NetG::forward: phone 需要 [B, T50, C]");
    auto phone_local = phone.detach().to(device).to(torch::kFloat32);
    const int64_t batch = phone_local.size(0);

    auto lengths = phone_lengths.detach().to(device).to(torch::kLong).reshape({-1});
    TORCH_CHECK(lengths.numel() == batch, "NetG::forward: phone_lengths 必须是 [B]");
    auto sid_local = sid.detach().to(device).to(torch::kLong).reshape({-1});
    TORCH_CHECK(sid_local.numel() == batch, "NetG::forward: sid 必须是 [B]");

    // ---- 1) 原始 50 Hz 特征 ×2 最近邻插值到 100 Hz（与推理管线一致）----
    auto feats = torch::nn::functional::interpolate(
                     phone_local.permute({0, 2, 1}),
                     torch::nn::functional::InterpolateFuncOptions()
                         .scale_factor(std::vector<double>{2.0})
                         .mode(torch::kNearest))
                     .permute({0, 2, 1});  // [B, T100, C]
    const int64_t length100 = feats.size(1);
    auto lengths100 = (lengths * 2).clamp_max(length100);

    // ---- 1.5) 从 weight_g/weight_v 折叠出卷积权重（表达式与推理 load 逐位一致，
    //           每次前向都重新折叠以保留 autograd 到 g/v）----
    const auto folded = fold_trainables(weights);
    const auto encoder = load_text_encoder(folded, config);
    const auto flow_params = load_flow(folded, config);
    const auto decoder = load_generator(folded, config);
    const auto emb_g = require_param(folded, "emb_g.weight");

    // ---- 2) pitch / pitchf（100 Hz）----
    std::optional<torch::Tensor> pitch_arg;
    torch::Tensor f0;
    if (config.if_f0 != 0) {
        TORCH_CHECK(pitch.defined() && pitch.dim() == 2, "NetG::forward: pitch 需要 [B, T100]");
        auto pitch_local = pitch.detach().to(device).to(torch::kLong);
        TORCH_CHECK(pitch_local.size(0) == batch && pitch_local.size(1) == length100,
                    "NetG::forward: pitch 形状应为 [B, T100]（T100 = 2*T50）");
        TORCH_CHECK(pitchf.defined() && pitchf.dim() == 2,
                    "NetG::forward: pitchf 需要 [B, T100]");
        f0 = pitchf.detach().to(device).to(torch::kFloat32);
        TORCH_CHECK(f0.size(0) == batch && f0.size(1) == length100,
                    "NetG::forward: pitchf 形状应为 [B, T100]（T100 = 2*T50）");
        pitch_arg = pitch_local;
    }

    // ---- 3) enc_p → m_p / logs_p / x_mask ----
    const auto stats = text_encoder_forward(encoder, feats, pitch_arg, lengths100);
    const int64_t inter = encoder.out_channels;
    auto m_p = stats.slice(1, 0, inter);
    auto logs_p = stats.slice(1, inter, 2 * inter);
    // stats 已经乘过 x_mask；x_mask 需要单独保留
    auto x_mask = rvc::models::detail::netg::sequence_mask(lengths100, length100)
                      .unsqueeze(1)
                      .to(feats.dtype());

    // ---- 4) g = emb_g(sid).unsqueeze(-1) ----
    auto g = rvc::models::detail::netg::embedding_forward(emb_g, sid_local).unsqueeze(-1);

    // ---- 5) z_p = (m_p + exp(logs_p) * noise * 0.66666) * x_mask ----
    torch::Tensor noise_local;
    if (noise.defined()) {
        noise_local = noise.detach().to(device).to(torch::kFloat32);
        TORCH_CHECK(noise_local.sizes() == m_p.sizes(),
                    "NetG::forward: noise 形状应为 [B, inter_channels, T100]");
    } else {
        noise_local = torch::randn_like(m_p);
    }
    auto z_p = (m_p + torch::exp(logs_p) * noise_local * kZpNoiseScale) * x_mask;

    // ---- 6) flow reverse（推理方向）----
    auto z = apply_flow_reverse(flow_params, z_p, x_mask, g);

    // ---- 7) dec ----
    torch::Tensor source_noise_local;
    if (source_noise.defined()) {
        source_noise_local = source_noise.detach().to(device).to(torch::kFloat32);
    }
    torch::Tensor audio;
    if (config.if_f0 != 0) {
        audio = generator_forward(decoder, z * x_mask, f0, g, source_noise_local);
    } else {
        audio = generator_forward(decoder, z * x_mask, std::nullopt, g, source_noise_local);
    }
    return Output{audio, m_p, logs_p, z_p, z, x_mask};
}

NetG::NetG(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

NetG::~NetG() = default;

NetG::NetG(NetG&&) noexcept = default;

NetG& NetG::operator=(NetG&&) noexcept = default;

std::expected<std::unique_ptr<NetG>, std::string> NetG::load(
    const rvc::io::Checkpoint& checkpoint, torch::Device device) {
    auto config = rvc::models::parse_synthesizer_config(checkpoint);
    if (!config) {
        return std::unexpected("解析 net_g config 失败：" + config.error());
    }
    auto weights = prepare_trainables(checkpoint, device);
    if (!weights) {
        return std::unexpected(weights.error());
    }
    try {
        auto impl = std::make_unique<Impl>();
        impl->device = device;
        impl->config = *config;
        impl->weights = std::move(*weights);

        // 构造期校验：先用与推理一致的折叠 + 组件加载跑一遍（不建 autograd 图），
        // 尽早暴露缺权重/形状/配置问题。
        {
            torch::NoGradGuard no_grad;
            const auto folded = fold_trainables(impl->weights);
            (void)load_text_encoder(folded, impl->config);
            (void)load_flow(folded, impl->config);
            (void)load_generator(folded, impl->config);
            (void)require_param(folded, "emb_g.weight");
        }

        // 参数顺序必须**确定**（与 unordered_map 迭代序无关）：优化器状态（AdamW）按参数序号
        // 存进官方 ckpt，续训时再按同一顺序恢复。这里按权重名排序后收集，保证同一进程/不同进程、
        // 「从头训练」与「从检查点恢复」的 params 顺序一致（否则优化器 state 会落到错误参数上）。
        Collector collector;
        std::vector<std::string> weight_names;
        weight_names.reserve(impl->weights.size());
        for (const auto& [name, tensor] : impl->weights) {
            (void)tensor;
            weight_names.push_back(name);
        }
        std::sort(weight_names.begin(), weight_names.end());
        for (const std::string& name : weight_names) {
            collector.add(impl->weights.at(name));
        }
        impl->params = collector.take();
        if (impl->params.empty()) {
            return std::unexpected("没有收集到任何可训练参数");
        }
        if (impl->params.size() != impl->weights.size()) {
            return std::unexpected("可训练参数去重后数量与 state_dict 不一致（存在共享张量？）");
        }
        return std::unique_ptr<NetG>{new NetG(std::move(impl))};
    } catch (const std::exception& error) {
        return std::unexpected(std::string{"创建可训练 net_g 失败："} + error.what());
    }
}

NetG::Output NetG::forward(const torch::Tensor& phone,
                           const torch::Tensor& phone_lengths,
                           const torch::Tensor& pitch,
                           const torch::Tensor& pitchf,
                           const torch::Tensor& sid,
                           const torch::Tensor& noise,
                           const torch::Tensor& source_noise) const {
    if (impl_ == nullptr) {
        throw std::runtime_error("NetG::forward called on a moved-from model");
    }
    return impl_->forward(phone, phone_lengths, pitch, pitchf, sid, noise, source_noise);
}

torch::Tensor NetG::speaker_embedding(const torch::Tensor& sid) const {
    if (impl_ == nullptr) {
        throw std::runtime_error("NetG::speaker_embedding called on a moved-from model");
    }
    return impl_->speaker_embedding(sid);
}

NetG::Prior NetG::prior(const torch::Tensor& phone,
                        const torch::Tensor& phone_lengths,
                        const torch::Tensor& pitch) const {
    if (impl_ == nullptr) {
        throw std::runtime_error("NetG::prior called on a moved-from model");
    }
    return impl_->prior(phone, phone_lengths, pitch);
}

torch::Tensor NetG::flow_forward(const torch::Tensor& z,
                                 const torch::Tensor& y_mask,
                                 const torch::Tensor& g) const {
    if (impl_ == nullptr) {
        throw std::runtime_error("NetG::flow_forward called on a moved-from model");
    }
    return impl_->flow_forward(z, y_mask, g);
}

torch::Tensor NetG::flow_reverse(const torch::Tensor& z_p,
                                 const torch::Tensor& x_mask,
                                 const torch::Tensor& g) const {
    if (impl_ == nullptr) {
        throw std::runtime_error("NetG::flow_reverse called on a moved-from model");
    }
    return impl_->flow_reverse(z_p, x_mask, g);
}

torch::Tensor NetG::dec(const torch::Tensor& z,
                        const torch::Tensor& pitchf,
                        const torch::Tensor& g,
                        const torch::Tensor& source_noise) const {
    if (impl_ == nullptr) {
        throw std::runtime_error("NetG::dec called on a moved-from model");
    }
    return impl_->dec(z, pitchf, g, source_noise);
}

std::vector<torch::Tensor> NetG::parameters() const {
    if (impl_ == nullptr) {
        throw std::runtime_error("NetG::parameters called on a moved-from model");
    }
    return impl_->params;
}

std::unordered_map<std::string, torch::Tensor> NetG::state_dict() const {
    if (impl_ == nullptr) {
        throw std::runtime_error("NetG::state_dict called on a moved-from model");
    }
    return impl_->weights;
}

torch::Device NetG::device() const {
    if (impl_ == nullptr) {
        throw std::runtime_error("NetG::device called on a moved-from model");
    }
    return impl_->device;
}

int64_t NetG::sample_rate() const {
    return impl_->config.sr;
}

int64_t NetG::if_f0() const {
    return impl_->config.if_f0;
}

int64_t NetG::inter_channels() const {
    return impl_->config.inter_channels;
}

int64_t NetG::hop_length() const {
    return impl_->config.sr / 100;
}

void NetG::train_mode(bool training) {
    impl_->training = training;
}

bool NetG::training() const {
    return impl_->training;
}

}  // namespace rvc::train
