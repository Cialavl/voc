#include "lib/inference/models/rvc/v2/content_features.h"
#include "lib/inference/models/rvc/v1/content_features.h"
#include "rvc/train/base_model.hpp"

#include <format>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rvc::train {
namespace {

using rvc::io::Value;
using WeightMap = std::unordered_map<std::string, torch::Tensor>;

constexpr int64_t kSaveeConfigSize = 18;

torch::Tensor require_tensor(const WeightMap& weights, const std::string& name,
                             const char* what) {
    const auto it = weights.find(name);
    if (it == weights.end() || !it->second.defined()) {
        throw std::runtime_error(std::string{what} + "：底模权重缺少 " + name);
    }
    return it->second;
}

int64_t require_dim(const WeightMap& weights, const std::string& name, int64_t dim,
                    const char* what) {
    const auto tensor = require_tensor(weights, name, what);
    if (tensor.dim() <= dim) {
        throw std::runtime_error(std::string{what} + "：" + name + " 维度不足（dim=" +
                                 std::to_string(tensor.dim()) + "）");
    }
    return tensor.size(dim);
}

/// 统计连续编号的权重键数量：prefix + "0" + suffix、prefix + "1" + suffix …
int64_t count_numbered(const WeightMap& weights, const std::string& prefix,
                       const std::string& suffix) {
    int64_t count = 0;
    while (weights.find(prefix + std::to_string(count) + suffix) != weights.end()) {
        ++count;
    }
    return count;
}

std::vector<int64_t> numbered_kernels(const WeightMap& weights, const std::string& prefix,
                                      int64_t count, const char* what) {
    std::vector<int64_t> kernels;
    kernels.reserve(static_cast<size_t>(count));
    for (int64_t index = 0; index < count; ++index) {
        kernels.push_back(require_dim(weights, prefix + std::to_string(index) + ".weight_v", 2, what));
    }
    return kernels;
}

std::vector<int64_t> numbered_noise_kernels(const WeightMap& weights, int64_t count) {
    std::vector<int64_t> kernels;
    kernels.reserve(static_cast<size_t>(count));
    for (int64_t index = 0; index < count; ++index) {
        kernels.push_back(
            require_dim(weights, "dec.noise_convs." + std::to_string(index) + ".weight", 2,
                        "推断 noise_convs kernel 失败"));
    }
    return kernels;
}

bool same_vector(const std::vector<int64_t>& left, const std::vector<int64_t>& right) {
    return left == right;
}

std::string vector_text(const std::vector<int64_t>& values) {
    std::string text = "[";
    for (size_t index = 0; index < values.size(); ++index) {
        if (index != 0) {
            text += ",";
        }
        text += std::to_string(values[index]);
    }
    text += "]";
    return text;
}

/// RVC 官方生成器配置（40 kHz v2 在 WebUI 使用 v1/40k.json 的数据与上采样配置）。
/// noise_kernels = noise_convs.N.weight 的 kernel 序列（由 upsample_rates 的后缀乘积×2 得到）。
struct OfficialVariant {
    const char* version;
    int64_t text_channels;
    int64_t sample_rate;
    int64_t n_fft;
    std::vector<int64_t> upsample_rates;
    std::vector<int64_t> upsample_kernels;
    std::vector<int64_t> noise_kernels;
};

const std::vector<OfficialVariant>& official_variants() {
    static const std::vector<OfficialVariant> variants = {
        // v1 / 32k
        {"v1", models::v1::content_features, 32000, 1024, {10, 4, 2, 2, 2}, {16, 16, 4, 4, 4}, {64, 16, 8, 4, 1}},
        // v1 / 40k
        {"v1", models::v1::content_features, 40000, 2048, {10, 10, 2, 2}, {16, 16, 4, 4}, {80, 8, 4, 1}},
        // v1 / 48k
        {"v1", models::v1::content_features, 48000, 2048, {10, 6, 2, 2, 2}, {16, 16, 4, 4, 4}, {96, 16, 8, 4, 1}},
        // v2 / 32k
        {"v2", models::v2::content_features, 32000, 1024, {10, 8, 2, 2}, {20, 16, 4, 4}, {64, 8, 4, 1}},
        // v2 / 40k
        {"v2", models::v2::content_features, 40000, 2048, {10, 10, 2, 2}, {16, 16, 4, 4}, {80, 8, 4, 1}},
        // v2 / 48k
        {"v2", models::v2::content_features, 48000, 2048, {12, 10, 2, 2}, {24, 20, 4, 4}, {80, 8, 4, 1}},
    };
    return variants;
}

std::vector<Value> int_list_value(const std::vector<int64_t>& values) {
    std::vector<Value> items;
    items.reserve(values.size());
    for (const int64_t value : values) {
        items.push_back(Value::integer(value));
    }
    return items;
}

Value int_list(const std::vector<int64_t>& values) {
    return Value::list(int_list_value(values));
}

/// savee/webui 布局：config 已有，直接读关键字段。
TrainingBaseInfo normalize_savee(const rvc::io::Checkpoint& checkpoint) {
    TrainingBaseInfo info;
    const auto& config = checkpoint.config;
    const auto config_int = [&](size_t index) -> int64_t { return config[index].as_int(); };
    info.n_fft = 2 * (config_int(0) - 1);
    info.sample_rate = config_int(17);
    info.version = "v2";
    if (const auto it = checkpoint.metadata.find("version"); it != checkpoint.metadata.end()) {
        info.version = it->second.as_string();
    }
    info.if_f0 = 1;
    if (const auto it = checkpoint.metadata.find("f0"); it != checkpoint.metadata.end()) {
        info.if_f0 = it->second.as_int();
    }
    info.n_spk = config_int(15);
    if (const auto it = checkpoint.weight.find("emb_g.weight"); it != checkpoint.weight.end()) {
        info.n_spk = it->second.size(0);
    }
    if (info.sample_rate <= 0 || info.n_fft <= 0) {
        throw std::runtime_error("savee 底模的 config 非法（spec_channels/sr）");
    }
    info.layout_note = std::format("savee/webui 布局（weight+config）：version={} sr={} n_fft={} n_spk={}",
                                   info.version, info.sample_rate, info.n_fft, info.n_spk);
    return info;
}

/// 官方 download/训练检查点布局：{'model': {...}}，无 config，权重 float16。
TrainingBaseInfo normalize_download(rvc::io::Checkpoint& checkpoint) {
    const auto model_it = checkpoint.metadata.find("model");
    if (model_it == checkpoint.metadata.end() || !model_it->second.is_dict()) {
        throw std::runtime_error("底模既没有 savee config，也没有官方 download 布局的 'model' 字典");
    }
    WeightMap weights;
    for (const auto& [key, value] : model_it->second.as_dict()) {
        if (!key.is_string() || !value.is_tensor()) {
            throw std::runtime_error("官方 download 布局的 'model' 里有非 str→Tensor 条目");
        }
        weights.emplace(key.as_string(), value.as_tensor());
    }
    if (weights.empty()) {
        throw std::runtime_error("官方 download 布局的 'model' 为空");
    }

    // —— 从权重形状推断结构 ——
    const int64_t text_channels = require_dim(weights, "enc_p.emb_phone.weight", 1,
                                              "推断 text_channels 失败");
    const int64_t inter_channels = require_dim(weights, "enc_p.emb_phone.weight", 0,
                                               "推断 inter_channels 失败");
    const int64_t hidden_channels = require_dim(weights, "enc_p.encoder.attn_layers.0.conv_q.weight",
                                                0, "推断 hidden_channels 失败");
    const int64_t filter_channels = require_dim(weights, "enc_p.encoder.ffn_layers.0.conv_1.weight",
                                                0, "推断 filter_channels 失败");
    const int64_t ffn_kernel = require_dim(weights, "enc_p.encoder.ffn_layers.0.conv_1.weight", 2,
                                           "推断 ffn kernel 失败");
    const int64_t n_layers = count_numbered(weights, "enc_p.encoder.attn_layers.", ".conv_q.weight");
    const int64_t n_upsample =
        count_numbered(weights, "dec.ups.", ".weight_v");
    if (n_layers <= 0 || n_upsample <= 0) {
        throw std::runtime_error(std::format(
            "推断层数失败：n_layers={} n_upsample={}（不是 RVC 官方生成器结构？）", n_layers,
            n_upsample));
    }
    const int64_t spec_channels = require_dim(weights, "enc_q.pre.weight", 1,
                                              "推断 spec_channels 失败");
    const int64_t n_spk = require_dim(weights, "emb_g.weight", 0, "推断 n_spk 失败");
    const int64_t gin_channels = require_dim(weights, "emb_g.weight", 1, "推断 gin_channels 失败");
    const int64_t upsample_initial_channel = require_dim(weights, "dec.conv_pre.weight", 0,
                                                         "推断 upsample_initial_channel 失败");
    const std::vector<int64_t> upsample_kernels =
        numbered_kernels(weights, "dec.ups.", n_upsample, "推断 upsample_kernel_sizes 失败");
    const bool if_f0 = weights.find("dec.m_source.l_linear.weight") != weights.end();
    const auto noise_kernels = if_f0 ? numbered_noise_kernels(weights, n_upsample) : std::vector<int64_t>{};

    std::string version;
    if (text_channels == 256) {
        version = "v1";
    } else if (text_channels == 768) {
        version = "v2";
    } else {
        throw std::runtime_error(std::format(
            "推断版本失败：enc_p.emb_phone 输入通道={}（官方只有 256=v1 / 768=v2）", text_channels));
    }

    const OfficialVariant* matched = nullptr;
    for (const auto& variant : official_variants()) {
        if (variant.version != version || variant.text_channels != text_channels) {
            continue;
        }
        if (variant.upsample_rates.size() != static_cast<size_t>(n_upsample)) {
            continue;
        }
        if (!same_vector(variant.upsample_kernels, upsample_kernels) ||
            (if_f0 && !same_vector(variant.noise_kernels, noise_kernels))) {
            continue;
        }
        if (variant.n_fft / 2 + 1 != spec_channels) {
            continue;
        }
        if (matched != nullptr) {
            throw std::runtime_error("官方 download 布局底模匹配到多个 RVC 官方配置，无法唯一定位");
        }
        matched = &variant;
    }
    if (matched == nullptr) {
        throw std::runtime_error(std::format(
            "官方 download 布局底模结构不在 RVC 官方发布配置内：version={} text={} spec={} "
            "ups_kernels={} noise_kernels={}（官方只支持 v1/v2 × 32k/40k/48k 的标准结构）",
            version, text_channels, spec_channels, vector_text(upsample_kernels),
            vector_text(noise_kernels)));
    }
    const OfficialVariant& variant = *matched;

    // —— resblock 结构（官方固定 3 个 kernel：3/7/11，dilation 1/3/5）——
    const int64_t n_kernels = count_numbered(weights, "dec.resblocks.", ".convs1.0.weight_v") /
                             std::max<int64_t>(1, n_upsample);
    if (n_kernels <= 0) {
        throw std::runtime_error("推断 resblock 数量失败（dec.resblocks.* 缺失）");
    }
    std::vector<int64_t> resblock_kernels;
    resblock_kernels.reserve(static_cast<size_t>(n_kernels));
    for (int64_t index = 0; index < n_kernels; ++index) {
        resblock_kernels.push_back(require_dim(
            weights, "dec.resblocks." + std::to_string(index) + ".convs1.0.weight_v", 2,
            "推断 resblock kernel 失败"));
    }
    std::vector<Value> resblock_kernel_values = int_list_value(resblock_kernels);
    std::vector<Value> resblock_dilation_values;
    for (int64_t index = 0; index < n_kernels; ++index) {
        resblock_dilation_values.push_back(int_list({1, 3, 5}));
    }

    // —— 合成 18 项官方 config（与 process_ckpt.savee / configs/*.json 顺序一致）——
    std::vector<Value> config;
    config.reserve(kSaveeConfigSize);
    config.push_back(Value::integer(spec_channels));                 // 0 spec_channels
    config.push_back(Value::integer(32));                           // 1 segment_size（帧；savee 官方固定 32）
    config.push_back(Value::integer(inter_channels));               // 2
    config.push_back(Value::integer(hidden_channels));              // 3
    config.push_back(Value::integer(filter_channels));              // 4
    config.push_back(Value::integer(2));                            // 5 n_heads（官方恒 2；权重形状不可推断）
    config.push_back(Value::integer(n_layers));                     // 6
    config.push_back(Value::integer(ffn_kernel));                   // 7 kernel_size
    config.push_back(Value::integer(0));                            // 8 p_dropout（官方 config 为 int 0）
    config.push_back(Value::string("1"));                           // 9 resblock
    config.push_back(Value::list(std::move(resblock_kernel_values)));    // 10
    config.push_back(Value::list(std::move(resblock_dilation_values)));  // 11
    config.push_back(int_list(variant.upsample_rates));             // 12
    config.push_back(Value::integer(upsample_initial_channel));     // 13
    config.push_back(int_list(variant.upsample_kernels));           // 14
    config.push_back(Value::integer(n_spk));                        // 15
    config.push_back(Value::integer(gin_channels));                 // 16
    config.push_back(Value::integer(variant.sample_rate));          // 17

    checkpoint.weight = std::move(weights);
    checkpoint.config = std::move(config);
    checkpoint.metadata["version"] = Value::string(version);
    checkpoint.metadata["f0"] = Value::integer(if_f0 ? 1 : 0);
    checkpoint.metadata["sr"] = Value::integer(variant.sample_rate);

    TrainingBaseInfo info;
    info.sample_rate = variant.sample_rate;
    info.n_fft = variant.n_fft;
    info.n_spk = n_spk;
    info.if_f0 = if_f0 ? 1 : 0;
    info.version = version;
    info.download_layout = true;
    info.inferred_config = true;
    info.layout_note = std::format(
        "官方 download 布局（model/iteration/learning_rate，无 config）→ 从权重推断：version={} "
        "sr={} n_fft={} spec_channels={} inter={} hidden={} filter={} n_layers={} n_spk={} if_f0={} "
        "ups_rates={} ups_kernels={}",
        version, variant.sample_rate, variant.n_fft, spec_channels, inter_channels, hidden_channels,
        filter_channels, n_layers, n_spk, info.if_f0, vector_text(variant.upsample_rates),
        vector_text(variant.upsample_kernels));
    return info;
}

}  // namespace

std::expected<TrainingBaseInfo, std::string> normalize_training_base(
    rvc::io::Checkpoint& checkpoint, const std::string& source_path) {
    try {
        if (checkpoint.config.size() == static_cast<size_t>(kSaveeConfigSize)) {
            return normalize_savee(checkpoint);
        }
        if (!checkpoint.config.empty()) {
            return std::unexpected(std::format(
                "底模 config 大小非法：{}（savee 应为 18 项）：{}", checkpoint.config.size(),
                source_path));
        }
        return normalize_download(checkpoint);
    } catch (const std::exception& error) {
        return std::unexpected(std::format("底模格式归一化失败（{}）：{}", source_path,
                                           error.what()));
    }
}

}  // namespace rvc::train
