#include "lib/inference/models/hubert/hubert_base/detail/hubert/weights.hpp"

#include "rvc/models/weight_utils.hpp"

#include <ATen/ops/_weight_norm.h>
#include <format>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace rvc::models::detail::hubert {
namespace {

using StateDict = std::unordered_map<std::string, torch::Tensor>;

constexpr std::string_view kPositionalConvPrefix = "encoder.pos_conv_embed.conv.";
constexpr std::string_view kPositionalConvWeightG = "encoder.pos_conv_embed.conv.weight_g";
constexpr std::string_view kPositionalConvWeightV = "encoder.pos_conv_embed.conv.weight_v";
constexpr std::string_view kParametrizationSuffix0 = "parametrizations.weight.original0";
constexpr std::string_view kParametrizationSuffix1 = "parametrizations.weight.original1";

bool ends_with(std::string_view text, std::string_view suffix) {
    return text.size() >= suffix.size() && text.substr(text.size() - suffix.size()) == suffix;
}

std::string shape_text(const std::vector<int64_t>& shape) {
    std::string text = "(";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i != 0) {
            text += ", ";
        }
        text += std::to_string(shape[i]);
    }
    text += ")";
    return text;
}

std::string shape_text(const torch::Tensor& tensor) {
    return shape_text(tensor.sizes().vec());
}

torch::Tensor to_float(const torch::Tensor& tensor, const std::string& name) {
    if (!at::isFloatingType(tensor.scalar_type())) {
        throw std::runtime_error(std::format("tensor '{}' has non-floating dtype {}", name,
                                             c10::getScalarTypeAbbr(tensor.scalar_type())));
    }
    if (tensor.is_cuda()) {
        throw std::runtime_error(std::format("tensor '{}' is on CUDA（本模块只支持 CPU 权重）", name));
    }
    return tensor.detach().to(at::kFloat).contiguous();
}

/// transformers >= 4.36 的 parametrizations 布局里，weight_norm 的 g/v 叫
/// weight.parametrizations.original0/original1；共享折叠工具认的是 weight_g/weight_v。
/// 这里把键名统一成 weight_g/weight_v（本项目 hubert checkpoint 即此布局）。
void normalize_parametrization_keys(StateDict& state) {
    std::vector<std::pair<std::string, std::string>> renames;
    for (const auto& [name, tensor] : state) {
        (void)tensor;
        if (ends_with(name, kParametrizationSuffix0)) {
            renames.emplace_back(
                name, name.substr(0, name.size() - kParametrizationSuffix0.size()) + "weight_g");
        } else if (ends_with(name, kParametrizationSuffix1)) {
            renames.emplace_back(
                name, name.substr(0, name.size() - kParametrizationSuffix1.size()) + "weight_v");
        }
    }
    for (auto& [from, to] : renames) {
        auto node = state.extract(from);
        if (node.empty()) {
            continue;
        }
        node.key() = to;
        state.insert(std::move(node));
    }
}

/// 把 checkpoint 里的 positional conv weight_norm（dim=2）折叠成普通权重。
void fold_positional_conv(StateDict& state) {
    if (state.contains(std::string{kPositionalConvPrefix} + "weight")) {
        return;  // 已经是普通权重
    }
    const std::string g_key{kPositionalConvWeightG};
    const std::string v_key{kPositionalConvWeightV};
    if (!state.contains(g_key) || !state.contains(v_key)) {
        throw std::runtime_error(
            "positional conv weight not found（期待 encoder.pos_conv_embed.conv.weight 或 "
            "weight_g/weight_v、parametrizations.weight.original0/original1 成对出现）");
    }
    const auto folded = rvc::models::fold_weight_norm_prefix(
        state, kPositionalConvPrefix, /*dim=*/2);
    if (folded != 1 || !state.contains(std::string{kPositionalConvPrefix} + "weight")) {
        throw std::runtime_error(
            std::format("failed to fold positional conv weight_norm（折叠了 {} 层）", folded));
    }
}

/// 收集 checkpoint 里的 state_dict，并统一成 CPU fp32 连续张量。
///
/// assets/hubert_base/pytorch_model.bin 是裸 state_dict（顶层键就是参数名），
/// io::load_checkpoint 会把这类顶层张量放进 metadata；同时兼容 {"weight": {...}} 形式。
StateDict collect_state_dict(const io::Checkpoint& checkpoint) {
    StateDict state;
    for (const auto& [name, tensor] : checkpoint.weight) {
        state.emplace(name, to_float(tensor, name));
    }
    for (const auto& [name, value] : checkpoint.metadata) {
        if (value.is_tensor()) {
            state.emplace(name, to_float(value.as_tensor(), name));
        }
    }
    normalize_parametrization_keys(state);
    return state;
}

/// 带使用记录的权重读取器：缺失/形状不符立刻报错，最后再检查有没有漏读的张量。
class WeightLoader {
 public:
    WeightLoader(StateDict state, const HubertConfig& config)
        : state_(std::move(state)), config_(config) {}

    bool contains(const std::string& name) const { return state_.contains(name); }

    /// 读取并校验形状。
    torch::Tensor take(const std::string& name, std::vector<int64_t> expected_shape) {
        const auto it = state_.find(name);
        if (it == state_.end()) {
            throw std::runtime_error(std::format("missing tensor '{}' in hubert checkpoint", name));
        }
        used_.insert(name);
        if (it->second.sizes().vec() != expected_shape) {
            throw std::runtime_error(std::format("tensor '{}' has shape {} but expected {}", name,
                                                 shape_text(it->second),
                                                 shape_text(expected_shape)));
        }
        return it->second;
    }

    /// 确认 checkpoint 里没有多余/漏读的张量。
    void verify_all_used() const {
        for (const auto& [name, tensor] : state_) {
            if (used_.contains(name)) {
                continue;
            }
            // 训练期 SpecAugment 的可学习 mask 向量，eval 推理不使用。
            if (name == "masked_spec_embed") {
                if (tensor.sizes().vec() != std::vector<int64_t>{config_.hidden_size}) {
                    throw std::runtime_error(std::format(
                        "masked_spec_embed has shape {} but expected ({})", shape_text(tensor),
                        config_.hidden_size));
                }
                continue;
            }
            throw std::runtime_error(
                std::format("unexpected tensor in hubert checkpoint: '{}' {}", name, shape_text(tensor)));
        }
    }

 private:
    StateDict state_;
    const HubertConfig& config_;
    std::unordered_set<std::string> used_;
};

HubertWeights build_weights(WeightLoader& loader, const HubertConfig& config) {
    HubertWeights weights;
    const int64_t hidden = config.hidden_size;
    const int64_t intermediate = config.intermediate_size;
    const auto layer_count = static_cast<size_t>(config.num_hidden_layers);

    weights.conv_layers.resize(static_cast<size_t>(config.num_feat_extract_layers));
    for (size_t i = 0; i < weights.conv_layers.size(); ++i) {
        const int64_t in_dim = i == 0 ? 1 : config.conv_dim[i - 1];
        const int64_t out_dim = config.conv_dim[i];
        const std::string prefix = std::format("feature_extractor.conv_layers.{}.", i);
        ConvLayerWeights& layer = weights.conv_layers[i];
        layer.conv_weight =
            loader.take(prefix + "conv.weight", {out_dim, in_dim, config.conv_kernel[i]});
        if (config.conv_bias) {
            layer.conv_bias = loader.take(prefix + "conv.bias", {out_dim});
        }
        // group：只有第 0 层有 GroupNorm；layer：每层都有 LayerNorm。
        const bool has_norm = config.feat_extract_norm == "layer" || i == 0;
        if (has_norm) {
            layer.norm_weight = loader.take(prefix + "layer_norm.weight", {out_dim});
            layer.norm_bias = loader.take(prefix + "layer_norm.bias", {out_dim});
        }
    }

    if (config.feat_proj_layer_norm) {
        weights.feature_projection_layer_norm_weight = loader.take(
            "feature_projection.layer_norm.weight", {config.conv_dim.back()});
        weights.feature_projection_layer_norm_bias =
            loader.take("feature_projection.layer_norm.bias", {config.conv_dim.back()});
    }
    weights.feature_projection_weight =
        loader.take("feature_projection.projection.weight", {hidden, config.conv_dim.back()});
    weights.feature_projection_bias =
        loader.take("feature_projection.projection.bias", {hidden});

    weights.positional_conv_weight = loader.take(
        std::string{kPositionalConvPrefix} + "weight",
        {hidden, hidden / config.num_conv_pos_embedding_groups, config.num_conv_pos_embeddings});
    if (loader.contains(std::string{kPositionalConvPrefix} + "bias")) {
        weights.positional_conv_bias =
            loader.take(std::string{kPositionalConvPrefix} + "bias", {hidden});
    }

    weights.encoder_layer_norm_weight = loader.take("encoder.layer_norm.weight", {hidden});
    weights.encoder_layer_norm_bias = loader.take("encoder.layer_norm.bias", {hidden});

    weights.layers.resize(layer_count);
    for (size_t i = 0; i < layer_count; ++i) {
        const std::string prefix = std::format("encoder.layers.{}.", i);
        EncoderLayerWeights& layer = weights.layers[i];
        layer.q_weight = loader.take(prefix + "attention.q_proj.weight", {hidden, hidden});
        layer.q_bias = loader.take(prefix + "attention.q_proj.bias", {hidden});
        layer.k_weight = loader.take(prefix + "attention.k_proj.weight", {hidden, hidden});
        layer.k_bias = loader.take(prefix + "attention.k_proj.bias", {hidden});
        layer.v_weight = loader.take(prefix + "attention.v_proj.weight", {hidden, hidden});
        layer.v_bias = loader.take(prefix + "attention.v_proj.bias", {hidden});
        layer.out_weight = loader.take(prefix + "attention.out_proj.weight", {hidden, hidden});
        layer.out_bias = loader.take(prefix + "attention.out_proj.bias", {hidden});
        layer.ff_intermediate_weight =
            loader.take(prefix + "feed_forward.intermediate_dense.weight", {intermediate, hidden});
        layer.ff_intermediate_bias =
            loader.take(prefix + "feed_forward.intermediate_dense.bias", {intermediate});
        layer.ff_output_weight =
            loader.take(prefix + "feed_forward.output_dense.weight", {hidden, intermediate});
        layer.ff_output_bias = loader.take(prefix + "feed_forward.output_dense.bias", {hidden});
        layer.layer_norm_weight = loader.take(prefix + "layer_norm.weight", {hidden});
        layer.layer_norm_bias = loader.take(prefix + "layer_norm.bias", {hidden});
        layer.final_layer_norm_weight = loader.take(prefix + "final_layer_norm.weight", {hidden});
        layer.final_layer_norm_bias = loader.take(prefix + "final_layer_norm.bias", {hidden});
    }

    weights.final_proj_weight =
        loader.take("final_proj.weight", {config.classifier_proj_size, hidden});
    weights.final_proj_bias = loader.take("final_proj.bias", {config.classifier_proj_size});

    loader.verify_all_used();
    return weights;
}

void move_to(torch::Tensor& tensor, torch::Device device, torch::ScalarType dtype) {
    tensor = tensor.to(device, dtype);
}

void move_to(std::optional<torch::Tensor>& tensor, torch::Device device,
             torch::ScalarType dtype) {
    if (tensor.has_value()) {
        *tensor = tensor->to(device, dtype);
    }
}

}  // namespace

void HubertWeights::to(torch::Device device, torch::ScalarType dtype) {
    for (auto& layer : conv_layers) {
        move_to(layer.conv_weight, device, dtype);
        move_to(layer.conv_bias, device, dtype);
        move_to(layer.norm_weight, device, dtype);
        move_to(layer.norm_bias, device, dtype);
    }
    move_to(feature_projection_layer_norm_weight, device, dtype);
    move_to(feature_projection_layer_norm_bias, device, dtype);
    move_to(feature_projection_weight, device, dtype);
    move_to(feature_projection_bias, device, dtype);
    if (positional_conv_weight_g.defined() &&
        (dtype == torch::kHalf || positional_conv_weight.scalar_type() == torch::kHalf)) {
        // Transformers 在运行精度下求 positional conv 的 weight_norm。切换精度时从原始参数重算。
        auto g = positional_conv_weight_g.to(device, dtype).reshape({1, 1, -1});
        auto v = positional_conv_weight_v.to(device, dtype);
        positional_conv_weight = at::_weight_norm(v, g, 2).contiguous();
    } else {
        move_to(positional_conv_weight, device, dtype);
    }
    move_to(positional_conv_bias, device, dtype);
    move_to(encoder_layer_norm_weight, device, dtype);
    move_to(encoder_layer_norm_bias, device, dtype);
    for (auto& layer : layers) {
        move_to(layer.q_weight, device, dtype);
        move_to(layer.q_bias, device, dtype);
        move_to(layer.k_weight, device, dtype);
        move_to(layer.k_bias, device, dtype);
        move_to(layer.v_weight, device, dtype);
        move_to(layer.v_bias, device, dtype);
        move_to(layer.out_weight, device, dtype);
        move_to(layer.out_bias, device, dtype);
        move_to(layer.ff_intermediate_weight, device, dtype);
        move_to(layer.ff_intermediate_bias, device, dtype);
        move_to(layer.ff_output_weight, device, dtype);
        move_to(layer.ff_output_bias, device, dtype);
        move_to(layer.layer_norm_weight, device, dtype);
        move_to(layer.layer_norm_bias, device, dtype);
        move_to(layer.final_layer_norm_weight, device, dtype);
        move_to(layer.final_layer_norm_bias, device, dtype);
    }
    move_to(final_proj_weight, device, dtype);
    move_to(final_proj_bias, device, dtype);
}

std::expected<HubertWeights, std::string> load_hubert_weights(const io::Checkpoint& checkpoint,
                                                              const HubertConfig& config) {
    try {
        StateDict state = collect_state_dict(checkpoint);
        if (state.empty()) {
            return std::unexpected(
                "hubert checkpoint contains no tensors（期待 assets/hubert_base/pytorch_model.bin）");
        }
        const auto g = state.find(std::string{kPositionalConvWeightG});
        const auto v = state.find(std::string{kPositionalConvWeightV});
        torch::Tensor weight_g;
        torch::Tensor weight_v;
        if (!state.contains(std::string{kPositionalConvPrefix} + "weight") &&
            g != state.end() && v != state.end()) {
            weight_g = g->second;
            weight_v = v->second;
        }
        fold_positional_conv(state);
        WeightLoader loader(std::move(state), config);
        auto weights = build_weights(loader, config);
        weights.positional_conv_weight_g = std::move(weight_g);
        weights.positional_conv_weight_v = std::move(weight_v);
        return weights;
    } catch (const std::exception& error) {
        return std::unexpected(std::string{"failed to load hubert weights: "} + error.what());
    }
}

}  // namespace rvc::models::detail::hubert
