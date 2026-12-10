// HuBERT（HF wav2vec2 前端）的 C++ 推理实现。
//
// 逐行复刻 transformers 4.49 的 HubertModel.forward（post-norm、无 attention mask、
// eval 模式）：
//
//   feature_extractor: 7 层 Conv1d（无 padding）+ 第 0 层 GroupNorm + GELU
//   feature_projection: LayerNorm(512) + Linear(512→768)
//   encoder: positional Conv1d(768,768,128,groups=16,weight_norm dim=2) + GELU
//            → +残差 → LayerNorm → 12 × post-norm Transformer 层
//   v1: hidden_states[9]（第 8 个 encoder 层的输出）→ final_proj Linear(768→256)
//   v2: last_hidden_state（第 12 个 encoder 层的输出）
//
// 设备/dtype：load 后参数在 CPU + float32；to(device) / to(device, dtype) 迁移全部参数。
// extract 接受任意设备、float32/float16 的输入，内部统一搬到 device() 并转成 dtype()，
// 返回值也在 device()/dtype() 上；推理路径中不做 host 往返（trace 调试设施除外）。
// 原生 fp16 仅支持 CUDA；CPU + fp16 在 to() 时直接报错。
//
// 调试：设置环境变量 RVC_HUBERT_TRACE_DIR 后，会把各阶段中间量写成裸 fp32
// （<name>.bin + <name>.shape），可与 Python 参考逐层对照；默认不产生任何文件。
// trace 是调试设施（允许 host 中转），不要在生产推理路径中开启。

#include "rvc/models/hubert.hpp"

#include "lib/inference/models/hubert/hubert_base/detail/hubert/config.hpp"
#include "lib/inference/models/hubert/hubert_base/detail/hubert/weights.hpp"

#include <ATen/ops/scaled_dot_product_attention.h>
#include <torch/torch.h>

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <memory>
#include <optional>
#include <print>
#include <stdexcept>
#include <string>
#include <utility>

namespace rvc::models {
namespace {

using detail::hubert::EncoderLayerWeights;
using detail::hubert::HubertConfig;
using detail::hubert::HubertWeights;

/// HF 里 feature extractor 的 nn.GroupNorm / nn.LayerNorm 用的是默认 eps。
constexpr double kFeatureExtractorNormEps = 1e-5;

/// v1 取 hidden_states[9]；hidden_states[0] 是 pos-conv+LN 之后的输入，
/// 因此 hidden_states[9] 是第 8 个 encoder 层（0-based）的输出。
constexpr int64_t kV1LayerIndex = 8;

/// 校验 to(device, dtype) 的目标组合。
///
/// 只支持 float32/float16；fp16 只支持 CUDA 设备——CPU 上 half 的 conv/linear 内核
/// 不可用或极慢，数值也不可靠，因此直接拒绝而不是让后续算子在 CPU half 上失败。
void validate_device_dtype(torch::Device device, torch::ScalarType dtype) {
    if (dtype != at::kFloat && dtype != at::kHalf) {
        throw std::invalid_argument(std::format("HubertModel 只支持 float32/float16，收到 {}",
                                                c10::getScalarTypeAbbr(dtype)));
    }
    if (dtype == at::kHalf && device.type() != at::kCUDA) {
        throw std::invalid_argument(
            "HubertModel 的 fp16 推理只支持 CUDA 设备：CPU 上 half 卷积/矩阵乘内核不可用或极慢，"
            "且数值不可靠；CPU 请用 float32（to(device) 等价于 to(device, kFloat32)）");
    }
}

/// 调试用：把中间张量写成裸 fp32 文件（<dir>/<name>.bin + <name>.shape）。
/// 只有显式设置 RVC_HUBERT_TRACE_DIR 才生效；允许 .cpu() 中转（调试设施）。
class Trace {
 public:
    Trace() {
        const char* dir = std::getenv("RVC_HUBERT_TRACE_DIR");
        if (dir == nullptr || *dir == '\0') {
            return;
        }
        std::error_code error;
        dir_ = std::filesystem::path{dir};
        std::filesystem::create_directories(*dir_, error);
        if (error) {
            std::println(stderr, "[hubert] 无法创建 trace 目录 {}：{}", dir_.value().string(),
                         error.message());
            dir_.reset();
        }
    }

    bool enabled() const { return dir_.has_value(); }

    void dump(const std::string& name, const torch::Tensor& tensor) const {
        if (!dir_) {
            return;
        }
        const auto value = tensor.detach().to(torch::kCPU).to(torch::kFloat32).contiguous();
        const auto bin_path = dir_.value() / (name + ".bin");
        std::ofstream bin{bin_path, std::ios::binary};
        if (!bin) {
            std::println(stderr, "[hubert] 无法写入 trace 文件：{}", bin_path.string());
            return;
        }
        bin.write(static_cast<const char*>(value.const_data_ptr()),
                  static_cast<std::streamsize>(value.numel() * sizeof(float)));
        if (!bin) {
            std::println(stderr, "[hubert] 写入 trace 文件失败：{}", bin_path.string());
            return;
        }
        std::ofstream shape{dir_.value() / (name + ".shape")};
        shape << value.dim();
        for (int64_t dim = 0; dim < value.dim(); ++dim) {
            shape << ' ' << value.size(dim);
        }
        if (!shape) {
            std::println(stderr, "[hubert] 写入 trace 形状失败：{}", name);
        }
    }

 private:
    std::optional<std::filesystem::path> dir_;
};

/// LayerNorm 直接用 ATen 内核：half 输入在 CUDA 上内核内部以 fp32 累加（acc_type），
/// 与 HF 的 F.layer_norm(half) 行为一致，因此不需要手工 upcast。
torch::Tensor layer_norm(const torch::Tensor& input, const torch::Tensor& weight,
                         const torch::Tensor& bias, double eps) {
    return at::layer_norm(input, {input.size(-1)}, weight, bias, eps);
}

torch::Tensor residual_layer_norm(const torch::Tensor& residual, const torch::Tensor& update,
                                  const torch::Tensor& weight, const torch::Tensor& bias, double eps) {
    if (residual.scalar_type() == torch::kFloat16) {
        // Keep the residual addition and normalization in one FP32 accumulation.
        auto sum = residual.to(torch::kFloat32) + update;
        return layer_norm(sum, weight.to(torch::kFloat32), bias.to(torch::kFloat32), eps).to(torch::kFloat16);
    }
    return layer_norm(residual + update, weight, bias, eps);
}

torch::Tensor linear(const torch::Tensor& input, const torch::Tensor& weight,
                     const torch::Tensor& bias) {
    return at::linear(input, weight, bias);
}

/// GroupNorm（[B, C, T]，num_groups 个组，组内对 C/G × T 做归一化）。
///
/// 不用 at::group_norm：本工程使用的 LibTorch 构建里该 CPU 内核与 PyTorch 2.4.1
/// 参考实现的数值不一致（实测 hubert-base 首层 GroupNorm 输出 max_abs≈2.9e-2，
/// 而本手工实现与参考差 ≈3e-6），会直接破坏 1e-4 的对齐目标。
/// 这里用 tensor 原语按定义计算（均值/有偏方差 + rsqrt），逐元素运算顺序与
/// Python 的 F.group_norm 等价，误差只在 fp32 舍入量级。
///
/// fp16 推理时统计量（均值/方差/rsqrt/affine）先在 float32 里算完再 cast 回原 dtype：
/// half 归约在「长序列 + 小动态范围」下会放大舍入误差（本模块首层 T≈10205），
/// 与 fp32 参考的偏差不可接受。卷积/线性层仍走 half 内核（CUDA 内部同样 fp32 累加）。
torch::Tensor group_norm(const torch::Tensor& input, int64_t num_groups,
                         const torch::Tensor& weight, const torch::Tensor& bias, double eps) {
    const auto input_dtype = input.scalar_type();
    const bool upcast = input_dtype != at::kFloat;
    const torch::Tensor work_input = upcast ? input.to(at::kFloat) : input;
    const torch::Tensor work_weight = upcast ? weight.to(at::kFloat) : weight;
    const torch::Tensor work_bias = upcast ? bias.to(at::kFloat) : bias;

    const int64_t batch = work_input.size(0);
    const int64_t channels = work_input.size(1);
    const int64_t length = work_input.size(2);
    const int64_t group_size = channels / num_groups;
    auto grouped = work_input.view({batch, num_groups, group_size * length});
    const auto mean = grouped.mean({-1}, /*keepdim=*/true);
    const auto variance = grouped.var({-1}, /*unbiased=*/false, /*keepdim=*/true);
    auto normalized = (grouped - mean) * (variance + eps).pow(-0.5);
    normalized = normalized.view({batch, channels, length});
    auto output = normalized * work_weight.view({1, channels, 1}) + work_bias.view({1, channels, 1});
    return upcast ? output.to(input_dtype) : output;
}

/// HubertFeatureEncoder：input_values [B, N] → [B, conv_dim[-1], T]。
torch::Tensor feature_extractor(const HubertConfig& config, const HubertWeights& weights,
                                const torch::Tensor& input_values, const Trace& trace) {
    torch::Tensor hidden = input_values.unsqueeze(1);  // [B, 1, N]
    for (size_t i = 0; i < weights.conv_layers.size(); ++i) {
        const auto& layer = weights.conv_layers[i];
        hidden = at::conv1d(hidden, layer.conv_weight, layer.conv_bias,
                            {config.conv_stride[i]}, {0}, {1}, 1);
        trace.dump("fe_layer" + std::to_string(i) + "_conv", hidden);
        if (layer.norm_weight.has_value()) {
            if (config.feat_extract_norm == "group") {
                hidden = group_norm(hidden, config.conv_dim[i], *layer.norm_weight,
                                    *layer.norm_bias, kFeatureExtractorNormEps);
                trace.dump("fe_layer" + std::to_string(i) + "_norm", hidden);
            } else {
                hidden = at::layer_norm(hidden.transpose(1, 2), {config.conv_dim[i]},
                                        *layer.norm_weight, *layer.norm_bias,
                                        kFeatureExtractorNormEps)
                             .transpose(1, 2);
            }
        }
        hidden = at::gelu(hidden, "none");
        trace.dump("fe_layer" + std::to_string(i), hidden);
    }
    return hidden;
}

/// CUDA FP16 使用 Transformers 的 SDPA 路径，其他精度保留已有的 eager 路径。
torch::Tensor multi_head_attention(const torch::Tensor& hidden_states,
                                   const EncoderLayerWeights& weights, int64_t num_heads,
                                   double scale) {
    const int64_t batch = hidden_states.size(0);
    const int64_t time = hidden_states.size(1);
    const int64_t hidden = hidden_states.size(2);
    const int64_t head_dim = hidden / num_heads;

    auto query = linear(hidden_states, weights.q_weight, weights.q_bias);
    auto key = linear(hidden_states, weights.k_weight, weights.k_bias);
    auto value = linear(hidden_states, weights.v_weight, weights.v_bias);

    const auto to_heads = [batch, time, num_heads, head_dim](const torch::Tensor& tensor) {
        return tensor.view({batch, time, num_heads, head_dim}).transpose(1, 2);
    };
    torch::Tensor output;
    if (query.is_cuda() && query.scalar_type() == torch::kFloat16) {
        output = at::scaled_dot_product_attention(to_heads(query), to_heads(key), to_heads(value),
                                                   {}, 0.0, false, scale);
    } else {
        const auto flatten_heads = [&](const torch::Tensor& tensor) {
            return to_heads(tensor).contiguous().view({batch * num_heads, time, head_dim});
        };
        query = flatten_heads(query) * scale;
        key = flatten_heads(key);
        value = flatten_heads(value);
        auto attention = at::softmax(at::bmm(query, key.transpose(1, 2)), -1);
        output = at::bmm(attention, value).view({batch, num_heads, time, head_dim});
    }
    auto merged = output.transpose(1, 2).contiguous().view({batch, time, hidden});
    return linear(merged, weights.out_weight, weights.out_bias);
}

/// 按 config 的 conv 参数推算 feature extractor 输出帧数；长度不足时返回 0。
int64_t feature_frame_count(const HubertConfig& config, int64_t input_length) {
    int64_t length = input_length;
    for (size_t i = 0; i < config.conv_dim.size(); ++i) {
        const int64_t kernel = config.conv_kernel[i];
        if (length < kernel) {
            return 0;
        }
        length = (length - kernel) / config.conv_stride[i] + 1;
    }
    return length;
}

/// 校验并规整输入：接受 [N] 或 [B, N] 的 float32/float16，返回连续的 [B, N]；
/// 设备与 dtype 的归一化（.to(device(), dtype())）在 extract 里统一完成。
torch::Tensor prepare_input(const HubertConfig& config, const torch::Tensor& audio) {
    const auto input_dtype = audio.scalar_type();
    if (input_dtype != at::kFloat && input_dtype != at::kHalf) {
        throw std::invalid_argument(std::format("hubert audio must be float32 or float16, got {}",
                                                c10::getScalarTypeAbbr(input_dtype)));
    }
    torch::Tensor input;
    if (audio.dim() == 1) {
        input = audio.unsqueeze(0);
    } else if (audio.dim() == 2) {
        input = audio;
    } else {
        throw std::invalid_argument(
            std::format("hubert audio must be 1-D [N] or 2-D [B, N], got {} dims", audio.dim()));
    }
    if (input.size(0) <= 0) {
        throw std::invalid_argument("hubert audio batch is empty");
    }
    if (input.size(1) <= 0) {
        throw std::invalid_argument("hubert audio is empty");
    }
    if (feature_frame_count(config, input.size(1)) <= 0) {
        throw std::invalid_argument(
            std::format("hubert audio too short: {} samples（7 层 conv 后没有输出帧）",
                        input.size(1)));
    }
    return input.contiguous();
}

/// 完整前向；返回 last_hidden_state [B, T, 768]。
/// v1_hidden 非空时，额外写入 hidden_states[9]（第 8 层的输出）。
torch::Tensor run_encoder(const HubertConfig& config, const HubertWeights& weights,
                          const torch::Tensor& input_values, torch::Tensor* v1_hidden,
                          const Trace& trace) {
    auto extracted = feature_extractor(config, weights, input_values, trace);  // [B, 512, T]
    trace.dump("fe_out", extracted);
    auto hidden = extracted.transpose(1, 2).contiguous();  // [B, T, 512]

    if (config.feat_proj_layer_norm) {
        hidden = layer_norm(hidden, *weights.feature_projection_layer_norm_weight,
                            *weights.feature_projection_layer_norm_bias, config.layer_norm_eps);
    }
    hidden = linear(hidden, weights.feature_projection_weight, weights.feature_projection_bias);
    trace.dump("proj", hidden);

    auto positional = hidden.transpose(1, 2);  // [B, 768, T]
    positional = at::conv1d(positional, weights.positional_conv_weight,
                            weights.positional_conv_bias, {1},
                            {config.num_conv_pos_embeddings / 2}, {1},
                            config.num_conv_pos_embedding_groups);
    if (config.num_conv_pos_embeddings % 2 == 0) {
        positional = positional.slice(2, 0, positional.size(2) - 1);
    }
    positional = at::gelu(positional, "none").transpose(1, 2).contiguous();
    trace.dump("pos_conv", positional);

    hidden = residual_layer_norm(hidden, positional, weights.encoder_layer_norm_weight,
                                 weights.encoder_layer_norm_bias, config.layer_norm_eps);
    trace.dump("enc_input", hidden);

    for (size_t i = 0; i < weights.layers.size(); ++i) {
        const EncoderLayerWeights& layer = weights.layers[i];
        const auto residual = hidden;
        const auto attention =
            multi_head_attention(hidden, layer, config.num_attention_heads, config.attention_scale);
        hidden = residual_layer_norm(residual, attention, layer.layer_norm_weight,
                                     layer.layer_norm_bias, config.layer_norm_eps);

        auto feed_forward = linear(hidden, layer.ff_intermediate_weight, layer.ff_intermediate_bias);
        feed_forward = at::gelu(feed_forward, "none");
        feed_forward = linear(feed_forward, layer.ff_output_weight, layer.ff_output_bias);
        hidden = residual_layer_norm(hidden, feed_forward, layer.final_layer_norm_weight,
                                     layer.final_layer_norm_bias, config.layer_norm_eps);

        if (v1_hidden != nullptr && static_cast<int64_t>(i) == kV1LayerIndex) {
            *v1_hidden = hidden;
        }
        switch (static_cast<int64_t>(i)) {
            case 0:
                trace.dump("layer0", hidden);
                break;
            case 8:
                trace.dump("layer8", hidden);
                break;
            case 9:
                trace.dump("layer9", hidden);
                break;
            case 10:
                trace.dump("layer10", hidden);
                break;
            case 11:
                trace.dump("layer11", hidden);
                break;
            default:
                break;
        }
    }
    return hidden;
}

}  // namespace

struct HubertModel::Impl {
    Impl(HubertConfig model_config, HubertWeights model_weights)
        : config(std::move(model_config)), weights(std::move(model_weights)) {}

    /// 迁移全部参数到 device 并统一转换为 dtype（fp32→fp16 有舍入，其余无损）。
    void to(torch::Device target, torch::ScalarType target_dtype) {
        validate_device_dtype(target, target_dtype);
        weights.to(target, target_dtype);
        device_ = target;
        dtype_ = target_dtype;
    }

    torch::Device device() const { return device_; }

    torch::ScalarType dtype() const { return dtype_; }

    torch::Tensor extract(const torch::Tensor& audio, bool v1) const {
        torch::NoGradGuard no_grad;
        if (v1 && config.num_hidden_layers <= kV1LayerIndex) {
            throw std::invalid_argument(
                std::format("hubert v1 requires at least {} encoder layers, config has {}",
                            kV1LayerIndex + 1, config.num_hidden_layers));
        }
        // 输入可能来自任意设备/dtype：校验后统一搬到参数所在设备并转成参数 dtype，
        // 之后的算子全部在 (device_, dtype_) 上完成，返回值也在该设备/dtype 上。
        const auto input = prepare_input(config, audio).to(device_, dtype_).contiguous();
        trace.dump("waveform", input);
        if (!v1) {
            auto last_hidden = run_encoder(config, weights, input, nullptr, trace);
            trace.dump("v2", last_hidden);
            return last_hidden;
        }
        torch::Tensor v1_hidden;
        auto last_hidden = run_encoder(config, weights, input, &v1_hidden, trace);
        (void)last_hidden;
        auto projected = linear(v1_hidden, weights.final_proj_weight, weights.final_proj_bias);
        trace.dump("v1", projected);
        return projected;
    }

    void dump_weights() const {
        if (!trace.enabled()) {
            return;
        }
        trace.dump("w_pos_w", weights.positional_conv_weight);
        for (size_t i = 0; i < weights.conv_layers.size(); ++i) {
            const auto& layer = weights.conv_layers[i];
            const std::string prefix = "w_conv" + std::to_string(i);
            trace.dump(prefix, layer.conv_weight);
            if (layer.norm_weight.has_value()) {
                trace.dump(prefix + "_norm_w", *layer.norm_weight);
                trace.dump(prefix + "_norm_b", *layer.norm_bias);
            }
        }
        trace.dump("w_fe_proj_w", weights.feature_projection_weight);
        trace.dump("w_fe_proj_b", weights.feature_projection_bias);
        if (weights.feature_projection_layer_norm_weight.has_value()) {
            trace.dump("w_fe_proj_ln_w", *weights.feature_projection_layer_norm_weight);
            trace.dump("w_fe_proj_ln_b", *weights.feature_projection_layer_norm_bias);
        }
        if (!weights.layers.empty()) {
            trace.dump("w_attn0_q_w", weights.layers.front().q_weight);
            trace.dump("w_ff0_int_w", weights.layers.front().ff_intermediate_weight);
        }
        trace.dump("w_final_proj_w", weights.final_proj_weight);
    }

    HubertConfig config;
    HubertWeights weights;
    Trace trace;
    /// 参数所在设备；加载后默认 CPU，to() 之后随之改变。
    torch::Device device_ = torch::kCPU;
    /// 参数 dtype；加载后默认 float32，to(device, dtype) 之后随之改变。
    torch::ScalarType dtype_ = torch::kFloat32;
};

std::expected<std::unique_ptr<HubertModel>, std::string> HubertModel::load(
    const io::Checkpoint& weights, const std::filesystem::path& config_json) {
    auto config = detail::hubert::parse_hubert_config(config_json);
    if (!config) {
        return std::unexpected(std::move(config.error()));
    }
    auto resolved_weights = detail::hubert::load_hubert_weights(weights, *config);
    if (!resolved_weights) {
        return std::unexpected(std::move(resolved_weights.error()));
    }
    try {
        auto impl = std::make_unique<Impl>(std::move(*config), std::move(*resolved_weights));
        impl->dump_weights();
        // 构造函数是私有的，这里不能用 std::make_unique。
        return std::unique_ptr<HubertModel>{new HubertModel(std::move(impl))};
    } catch (const std::exception& error) {
        return std::unexpected(std::string{"failed to create hubert model: "} + error.what());
    }
}

HubertModel::HubertModel(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

HubertModel::~HubertModel() = default;

HubertModel::HubertModel(HubertModel&&) noexcept = default;

HubertModel& HubertModel::operator=(HubertModel&&) noexcept = default;

torch::Tensor HubertModel::extract(const torch::Tensor& audio, bool v1) const {
    if (impl_ == nullptr) {
        throw std::runtime_error("HubertModel::extract called on a moved-from model");
    }
    return impl_->extract(audio, v1);
}

void HubertModel::to(torch::Device device) {
    // 保持旧语义：设备迁移 + float32。
    to(device, torch::kFloat32);
}

void HubertModel::to(torch::Device device, torch::ScalarType dtype) {
    if (impl_ == nullptr) {
        throw std::runtime_error("HubertModel::to called on a moved-from model");
    }
    impl_->to(device, dtype);
}

torch::Device HubertModel::device() const {
    if (impl_ == nullptr) {
        throw std::runtime_error("HubertModel::device called on a moved-from model");
    }
    return impl_->device();
}

torch::ScalarType HubertModel::dtype() const {
    if (impl_ == nullptr) {
        throw std::runtime_error("HubertModel::dtype called on a moved-from model");
    }
    return impl_->dtype();
}

}  // namespace rvc::models
