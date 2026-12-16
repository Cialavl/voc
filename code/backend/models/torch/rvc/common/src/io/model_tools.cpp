module;

#include <torch/types.h>

#include <boost/json.hpp>

#include <cmath>

#ifdef _WIN32
#include <windows.h>
#endif

module rvc.io;
import std;
import voc.models.rvc.v1.content_features;
import voc.models.rvc.v2.content_features;

extern "C++" {
namespace rvc::io {
namespace {

using Item = std::pair<Value, Value>;

const Value* dict_find(const Value& root, std::string_view key) {
    return root.is_dict() ? root.find(key) : nullptr;
}

std::string value_string_or_empty(const Value& value) {
    return value.is_string() ? value.as_string() : std::string{};
}

std::optional<int64_t> value_int(const Value* value) {
    if (value == nullptr) {
        return std::nullopt;
    }
    if (value->is_int()) {
        return value->as_int();
    }
    if (value->is_double()) {
        return static_cast<int64_t>(value->as_double());
    }
    return std::nullopt;
}

std::vector<Value> sequence_values(const Value& value) {
    if (!value.is_sequence()) {
        return {};
    }
    return value.as_sequence();
}

std::expected<WeightMap, std::string> weight_map_from_value(const Value& dict,
                                                             std::string_view what) {
    if (!dict.is_dict()) {
        return std::unexpected(std::string(what) + " 不是 dict（不是合法的 RVC .pth？）");
    }
    WeightMap weight;
    for (const auto& [key, value] : dict.as_dict()) {
        if (!key.is_string()) {
            return std::unexpected(std::string(what) + " 里有非字符串键");
        }
        if (!value.is_tensor()) {
            return std::unexpected(std::string(what) + " 的 '" + key.as_string() +
                                  "' 不是 Tensor");
        }
        weight.emplace(key.as_string(), value.as_tensor());
    }
    if (weight.empty()) {
        return std::unexpected(std::string(what) + " 为空");
    }
    return weight;
}

/// 取某模块的 kernel 长度：权重可能是折叠后的 .weight（savee），或 weight_norm 的 .weight_v。
std::optional<int64_t> conv_kernel(const WeightMap& weight, const std::string& base) {
    for (const std::string suffix : {".weight_v", ".weight"}) {
        const auto it = weight.find(base + suffix);
        if (it == weight.end() || !it->second.defined()) {
            continue;
        }
        if (it->second.dim() < 3) {
            continue;
        }
        return it->second.size(2);
    }
    return std::nullopt;
}

int64_t count_numbered(const WeightMap& weight, const std::string& prefix,
                       const std::string& suffix) {
    int64_t count = 0;
    while (weight.find(prefix + std::to_string(count) + suffix) != weight.end()) {
        ++count;
    }
    return count;
}

std::string vector_text(const std::vector<int64_t>& values) {
    std::string text = "[";
    for (size_t i = 0; i < values.size(); ++i) {
        if (i != 0) text += ",";
        text += std::to_string(values[i]);
    }
    return text + "]";
}

/// 官方发布的 v1/v2 生成器结构（configs/v1|v2/*.json）。
/// ups_kernels = dec.ups.N.weight 的 kernel 序列；noise_kernels = dec.noise_convs.N.weight 的
/// kernel 序列（由 upsample_rates 的后缀乘积决定）。
struct OfficialVariant {
    const char* version;
    int64_t text_channels;
    int64_t sample_rate;
    int64_t n_fft;
    std::vector<int64_t> ups_kernels;
    std::vector<int64_t> noise_kernels;
};

const std::vector<OfficialVariant>& official_variants() {
    static const std::vector<OfficialVariant> variants = {
        {"v1", models::v1::content_features, 32000, 1024, {16, 16, 4, 4, 4}, {64, 16, 8, 4, 1}},
        {"v1", models::v1::content_features, 40000, 2048, {16, 16, 4, 4}, {80, 8, 4, 1}},
        {"v1", models::v1::content_features, 48000, 2048, {16, 16, 4, 4, 4}, {96, 16, 8, 4, 1}},
        {"v2", models::v2::content_features, 32000, 1024, {20, 16, 4, 4}, {64, 8, 4, 1}},
        {"v2", models::v2::content_features, 40000, 2048, {16, 16, 4, 4}, {80, 8, 4, 1}},
        {"v2", models::v2::content_features, 48000, 2048, {24, 20, 4, 4}, {80, 8, 4, 1}},
    };
    return variants;
}

Value int_list(std::initializer_list<int64_t> values) {
    std::vector<Value> items;
    items.reserve(values.size());
    for (const int64_t value : values) {
        items.push_back(Value::integer(value));
    }
    return Value::list(std::move(items));
}

Value int_list_vec(const std::vector<int64_t>& values) {
    std::vector<Value> items;
    items.reserve(values.size());
    for (const int64_t value : values) {
        items.push_back(Value::integer(value));
    }
    return Value::list(std::move(items));
}

Value nested_int_list(std::initializer_list<std::vector<int64_t>> values) {
    std::vector<Value> items;
    items.reserve(values.size());
    for (const auto& value : values) {
        items.push_back(int_list_vec(value));
    }
    return Value::list(std::move(items));
}

bool same_shape(const torch::Tensor& a, const torch::Tensor& b) {
    return a.sizes() == b.sizes();
}

std::string shape_text(const torch::Tensor& tensor) {
    std::string text = "[";
    for (int64_t i = 0; i < tensor.dim(); ++i) {
        if (i != 0) text += ",";
        text += std::to_string(tensor.size(i));
    }
    return text + "]";
}

/// 官方 process_ckpt.normalize_speaker_info 语义（固定 id 上限 110，不依赖 n_spk）。
Value normalize_speaker_value(const Value& speaker_info) {
    struct Entry {
        int64_t id;
        std::string name;
    };
    std::vector<Entry> entries;
    std::set<int64_t> seen;
    for (const auto& item : sequence_values(speaker_info)) {
        if (!item.is_dict()) continue;
        const Value* id_value = item.find("id");
        const Value* name_value = item.find("name");
        const auto id = value_int(id_value);
        if (!id.has_value() || name_value == nullptr || !name_value->is_string()) continue;
        if (*id < 0 || *id > 109) continue;
        if (name_value->as_string().empty()) continue;
        if (seen.contains(*id)) continue;
        seen.insert(*id);
        entries.push_back({*id, name_value->as_string()});
    }
    std::ranges::sort(entries, [](const Entry& a, const Entry& b) { return a.id < b.id; });
    std::vector<Value> items;
    items.reserve(entries.size());
    for (const auto& entry : entries) {
        items.push_back(Value::dict({{Value::string("id"), Value::integer(entry.id)},
                                     {Value::string("name"), Value::string(entry.name)}}));
    }
    return Value::list(std::move(items));
}

std::optional<torch::Tensor> find_tensor(const WeightMap& weight, const std::string& name) {
    const auto it = weight.find(name);
    if (it == weight.end() || !it->second.defined()) {
        return std::nullopt;
    }
    return it->second;
}

/// 读取并解析同目录 config.json 的 speaker_info（官方 extract_small_model 行为）。
std::optional<Value> sibling_speaker_info(const std::filesystem::path& model_path) {
    const auto config_path = model_path.parent_path() / "config.json";
    std::error_code error;
    if (!std::filesystem::is_regular_file(config_path, error) || error) {
        return std::nullopt;
    }
    std::ifstream stream(config_path);
    if (!stream) return std::nullopt;
    std::ostringstream buffer;
    buffer << stream.rdbuf();
    try {
        const auto root = boost::json::parse(buffer.str()).as_object();
        const auto it = root.find("speaker_info");
        if (it == root.end() || !it->value().is_array()) return std::nullopt;
        std::vector<Value> items;
        for (const auto& entry : it->value().as_array()) {
            if (!entry.is_object()) continue;
            const auto& object = entry.as_object();
            const auto id_it = object.find("id");
            const auto name_it = object.find("name");
            if (id_it == object.end() || name_it == object.end()) continue;
            if (!id_it->value().is_int64() || !name_it->value().is_string()) continue;
            items.push_back(Value::dict({{Value::string("id"),
                                         Value::integer(id_it->value().as_int64())},
                                        {Value::string("name"),
                                         Value::string(std::string(
                                             name_it->value().as_string().data(),
                                             name_it->value().as_string().size()))}}));
        }
        return Value::list(std::move(items));
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

/// 从输入 ckpt 的 metadata/config 解析声明值（savee）；训练检查点没有则空。
struct DeclaredInfo {
    std::optional<int64_t> sr;
    std::optional<int64_t> f0;
    std::optional<std::string> version;
};

DeclaredInfo declared_info(const ModelWeights& model) {
    DeclaredInfo declared;
    declared.sr = model.sr;
    declared.f0 = model.f0;
    declared.version = model.version;
    if (!declared.sr.has_value() && model.config.size() >= 18) {
        declared.sr = value_int(&model.config[17]);
    }
    return declared;
}

std::expected<InferredModelInfo, std::string> infer_structure(const WeightMap& weight,
                                                              std::optional<int64_t> sr_hint = {}) {
    const auto text_embedding = find_tensor(weight, "enc_p.emb_phone.weight");
    if (!text_embedding.has_value()) {
        return std::unexpected("无法推断结构：缺少 enc_p.emb_phone.weight");
    }
    if (text_embedding->dim() < 2) {
        return std::unexpected("无法推断结构：enc_p.emb_phone.weight 维度不足");
    }
    const int64_t text_channels = text_embedding->size(1);
    std::string version;
    if (text_channels == 256) {
        version = "v1";
    } else if (text_channels == 768) {
        version = "v2";
    } else {
        return std::unexpected(
            std::format("无法推断版本：enc_p.emb_phone 输入通道={}（官方只有 256=v1 / 768=v2）",
                        text_channels));
    }

    const int64_t n_upsample = count_numbered(weight, "dec.ups.", ".weight") > 0
                                  ? count_numbered(weight, "dec.ups.", ".weight")
                                  : count_numbered(weight, "dec.ups.", ".weight_v");
    if (n_upsample <= 0) {
        return std::unexpected("无法推断结构：缺少 dec.ups.* 权重");
    }
    std::vector<int64_t> ups_kernels;
    std::vector<int64_t> noise_kernels;
    const bool has_pitch = find_tensor(weight, "dec.m_source.l_linear.weight").has_value();
    for (int64_t i = 0; i < n_upsample; ++i) {
        const auto kernel = conv_kernel(weight, "dec.ups." + std::to_string(i));
        if (!kernel.has_value()) {
            return std::unexpected("无法推断结构：缺少 dec.ups." + std::to_string(i) + " 权重");
        }
        ups_kernels.push_back(*kernel);
        if (!has_pitch) continue;
        const auto noise = conv_kernel(weight, "dec.noise_convs." + std::to_string(i));
        if (!noise.has_value()) {
            return std::unexpected("无法推断结构：缺少 dec.noise_convs." + std::to_string(i) +
                                   " 权重");
        }
        noise_kernels.push_back(*noise);
    }

    int64_t spec_channels = 0;
    if (const auto enc_q = find_tensor(weight, "enc_q.pre.weight"); enc_q.has_value()) {
        if (enc_q->dim() >= 2) spec_channels = enc_q->size(1);
    }

    const OfficialVariant* matched = nullptr;
    for (const auto& variant : official_variants()) {
        if (variant.version != version || variant.text_channels != text_channels) continue;
        if (variant.ups_kernels != ups_kernels || (has_pitch && variant.noise_kernels != noise_kernels)) continue;
        // Exported non-F0 v1 weights omit the posterior and noise convolutions.
        // The 32 and 48 kHz variants then share the same transposed-convolution shapes.
        if (!has_pitch && spec_channels == 0 && sr_hint && variant.sample_rate != *sr_hint) continue;
        if (spec_channels != 0 && variant.n_fft / 2 + 1 != spec_channels) continue;
        if (matched != nullptr) {
            return std::unexpected("结构匹配到多个官方配置，无法唯一定位");
        }
        matched = &variant;
    }
    if (matched == nullptr) {
        return std::unexpected(std::format(
            "结构不在 RVC 官方发布配置内：version={} text={} spec={} ups_kernels={} "
            "noise_kernels={}",
            version, text_channels, spec_channels, vector_text(ups_kernels),
            vector_text(noise_kernels)));
    }
    InferredModelInfo info;
    info.version = version;
    info.sample_rate = matched->sample_rate;
    info.f0 = has_pitch ? 1 : 0;
    return info;
}

/// 官方 merge/extract_small_model 把 UI 采样率字符串（"48k"/"40k"/"32k"）原样写进 sr 字段。
std::string official_sr_tag(int64_t sample_rate) {
    switch (sample_rate) {
        case 32000:
            return "32k";
        case 40000:
            return "40k";
        case 48000:
            return "48k";
        default:
            return std::to_string(sample_rate);
    }
}

/// 校验/合并声明值与推断值，返回最终使用值。
std::expected<std::tuple<std::string, int64_t, int64_t>, std::string> resolve_info(
    const ModelWeights& model, const InferredModelInfo& inferred,
    const std::optional<std::string>& version, const std::optional<int64_t>& sr,
    const std::optional<int64_t>& f0, std::string_view who) {
    std::string final_version = version.value_or(model.version.value_or(inferred.version));
    int64_t final_sr = sr.value_or(model.sr.value_or(inferred.sample_rate));
    int64_t final_f0 = f0.value_or(model.f0.value_or(inferred.f0));
    const auto mismatch = [&](std::string_view what, auto expected, auto actual) {
        return std::format("{}：{} 与模型结构不一致（声明/请求={}，实际权重={}）", who, what,
                           expected, actual);
    };
    if (final_version != inferred.version) {
        return std::unexpected(mismatch("version", final_version, inferred.version));
    }
    if (final_sr != inferred.sample_rate) {
        return std::unexpected(mismatch("采样率", final_sr, inferred.sample_rate));
    }
    if (final_f0 != inferred.f0) {
        return std::unexpected(mismatch("f0", final_f0, inferred.f0));
    }
    return std::make_tuple(final_version, final_sr, final_f0);
}

}  // namespace

std::expected<std::string, std::string> show_model_info(const std::filesystem::path& path) {
    auto root = load_checkpoint_value(path);
    if (!root) {
        return std::unexpected(root.error());
    }
    if (!root->is_dict()) {
        return std::unexpected("模型检查点的顶层必须是字典");
    }
    const auto field = [&root](std::string_view key) -> std::string {
        const Value* value = root->find(key);
        if (!value || value->is_null()) {
            return "None";
        }
        return value->is_string() ? value->as_string() : value->debug();
    };
    return std::format("模型信息：{}\n采样率：{}\n是否使用音高引导：{}\n版本：{}",
                       field("info"), field("sr"), field("f0"), field("version"));
}

namespace {
template<class Write>
std::expected<void, std::string> commit_model(const std::filesystem::path& output, bool force,
                                              std::stop_token stop, Write write) {
    if (stop.stop_requested()) return std::unexpected("已取消");
    std::error_code error;
    const auto parent = output.parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent, error);
        if (error) {
            return std::unexpected("无法创建输出目录：" + error.message());
        }
    }
    std::random_device random;
    const auto staging = parent / std::format(".rvc-model-{:08x}{:08x}", random(), random());
    if (!std::filesystem::create_directory(staging, error)) {
        return std::unexpected("无法创建临时目录：" + error.message());
    }
    const auto temporary = staging / "model.pth";
    // 最后一个可取消点在正式文件替换前。提交成功后始终返回产物。
    auto cleanup = [&] {
        std::error_code ignored;
        std::filesystem::remove(temporary, ignored);
        std::filesystem::remove(staging, ignored);
    };
    std::expected<void, std::string> saved;
    try {
        saved = write(temporary);
    } catch (...) {
        cleanup();
        throw;
    }
    if (saved && stop.stop_requested()) saved = std::unexpected("已取消");
    if (saved) {
#ifdef _WIN32
        const DWORD flags = force ? MOVEFILE_REPLACE_EXISTING : 0;
        if (!MoveFileExW(temporary.c_str(), output.c_str(), flags)) {
            error = std::error_code(GetLastError(), std::system_category());
        }
#else
        if (force) {
            std::filesystem::rename(temporary, output, error);
        } else {
            std::filesystem::create_hard_link(temporary, output, error);
        }
#endif
        if (error) {
            saved = std::unexpected("无法写入输出模型：" + error.message());
        }
    }
    cleanup();
    return saved;
}
} // namespace

std::expected<void, std::string> change_model_info(const std::filesystem::path& path,
                                                  const std::filesystem::path& output,
                                                  std::string info, bool force, std::stop_token stop) {
    if (output.empty()) {
        return std::unexpected("缺少输出模型路径");
    }
    std::error_code error;
    if (!force && std::filesystem::exists(output, error)) {
        return std::unexpected("输出已存在（用 --force 覆盖）");
    }
    auto root = load_checkpoint_value(path);
    if (!root) {
        return std::unexpected(root.error());
    }
    if (!root->is_dict()) {
        return std::unexpected("模型检查点的顶层必须是字典");
    }
    root->set(Value::string("info"), Value::string(std::move(info)));

    return commit_model(output, force, stop, [&](const auto& temporary) {
        return save_value_checkpoint(temporary, *root);
    });
}

std::expected<ModelWeights, std::string> load_model_weights(const std::filesystem::path& path) {
    auto value = load_checkpoint_value(path);
    if (!value) {
        return std::unexpected(value.error());
    }
    if (!value->is_dict()) {
        return std::unexpected(path.string() + "：顶层不是 dict（不是 RVC .pth）");
    }
    ModelWeights model;
    if (const Value* nested = dict_find(*value, "model"); nested != nullptr) {
        auto weight = weight_map_from_value(*nested, "model");
        if (!weight) return std::unexpected(weight.error());
        model.weight = std::move(*weight);
        model.from_training_checkpoint = true;
    } else if (const Value* nested = dict_find(*value, "weight"); nested != nullptr) {
        auto weight = weight_map_from_value(*nested, "weight");
        if (!weight) return std::unexpected(weight.error());
        model.weight = std::move(*weight);
    } else {
        return std::unexpected(path.string() +
                               "：顶层既没有 weight（savee）也没有 model（训练检查点）");
    }
    if (const Value* config = dict_find(*value, "config"); config != nullptr) {
        model.config = sequence_values(*config);
    }
    model.sr = value_int(dict_find(*value, "sr"));
    model.f0 = value_int(dict_find(*value, "f0"));
    if (const Value* version = dict_find(*value, "version"); version != nullptr &&
        version->is_string()) {
        model.version = version->as_string();
    }
    if (const Value* info = dict_find(*value, "info"); info != nullptr && info->is_string()) {
        model.info = info->as_string();
    }
    if (const Value* speakers = dict_find(*value, "speaker_info"); speakers != nullptr) {
        model.speaker_info = *speakers;
    }
    return model;
}

std::expected<InferredModelInfo, std::string> infer_model_info(const WeightMap& weight) {
    return infer_structure(weight);
}

std::expected<std::vector<Value>, std::string> official_inference_config(
    int64_t sample_rate, std::string_view version) {
    const bool v1 = version == "v1";
    std::vector<Value> config;
    const auto base = [&](int64_t spec_channels, const Value& ups_kernels,
                          const Value& noise_kernels) {
        config = {
            Value::integer(spec_channels),
            Value::integer(32),
            Value::integer(192),
            Value::integer(192),
            Value::integer(768),
            Value::integer(2),
            Value::integer(6),
            Value::integer(3),
            Value::integer(0),
            Value::string("1"),
            int_list({3, 7, 11}),
            nested_int_list({{1, 3, 5}, {1, 3, 5}, {1, 3, 5}}),
            ups_kernels,
            Value::integer(512),
            noise_kernels,
            Value::integer(109),
            Value::integer(256),
            Value::integer(sample_rate),
        };
    };
    if (sample_rate == 32000) {
        if (v1) {
            base(513, int_list({10, 4, 2, 2, 2}), int_list({16, 16, 4, 4, 4}));
        } else {
            base(513, int_list({10, 8, 2, 2}), int_list({20, 16, 4, 4}));
        }
    } else if (sample_rate == 40000) {
        // 官方 extract_small_model 的 40k 分支不区分 version，固定 ups [10,10,2,2] /
        // kernels [16,16,4,4]（注意官方原表就是 4 项，照抄）。
        base(1025, int_list({10, 10, 2, 2}), int_list({16, 16, 4, 4}));
    } else if (sample_rate == 48000) {
        if (v1) {
            base(1025, int_list({10, 6, 2, 2, 2}), int_list({16, 16, 4, 4, 4}));
        } else {
            base(1025, int_list({12, 10, 2, 2}), int_list({24, 20, 4, 4}));
        }
    } else {
        return std::unexpected(std::format(
            "不支持的采样率 {}：官方 extract_small_model 只支持 32000/40000/48000", sample_rate));
    }
    return config;
}

Value normalize_speaker_info(const Value& speaker_info) {
    return normalize_speaker_value(speaker_info);
}

std::expected<void, std::string> merge_models(const std::filesystem::path& model_a,
                                              const std::filesystem::path& model_b,
                                              const std::filesystem::path& out_path,
                                              const MergeOptions& options) {
    if (!(options.alpha >= 0.0 && options.alpha <= 1.0)) {
        return std::unexpected("--alpha 必须在 [0, 1] 区间");
    }
    std::error_code error;
    if (std::filesystem::exists(out_path, error) && !options.force) {
        return std::unexpected("输出已存在（用 --force 覆盖）：" + out_path.string());
    }
    auto a = load_model_weights(model_a);
    if (!a) return std::unexpected("读取模型 A 失败：" + a.error());
    auto b = load_model_weights(model_b);
    if (!b) return std::unexpected("读取模型 B 失败：" + b.error());
    if (a->config.size() < 18) {
        return std::unexpected("模型融合需要 A 为 savee（含 config）；官方 merge 同样要求 ckpt1['config']");
    }
    const auto erase_enc_q = [](WeightMap& weight) {
        for (auto it = weight.begin(); it != weight.end();) {
            if (it->first.rfind("enc_q", 0) == 0) {
                it = weight.erase(it);
            } else {
                ++it;
            }
        }
    };
    erase_enc_q(a->weight);
    erase_enc_q(b->weight);
    std::vector<std::string> keys_a;
    keys_a.reserve(a->weight.size());
    for (const auto& [name, _] : a->weight) keys_a.push_back(name);
    std::vector<std::string> keys_b;
    keys_b.reserve(b->weight.size());
    for (const auto& [name, _] : b->weight) keys_b.push_back(name);
    std::ranges::sort(keys_a);
    std::ranges::sort(keys_b);
    if (keys_a != keys_b) {
        std::vector<std::string> only_a;
        std::vector<std::string> only_b;
        std::ranges::set_difference(keys_a, keys_b, std::back_inserter(only_a));
        std::ranges::set_difference(keys_b, keys_a, std::back_inserter(only_b));
        std::string detail;
        for (size_t i = 0; i < std::min<size_t>(only_a.size(), 5); ++i) {
            detail += (detail.empty() ? "" : ", ") + only_a[i];
        }
        for (size_t i = 0; i < std::min<size_t>(only_b.size(), 5); ++i) {
            detail += (detail.empty() ? "" : ", ") + only_b[i];
        }
        return std::unexpected("模型融合失败：两个模型的结构不一致（A " +
                               std::to_string(keys_a.size()) + " 项，B " +
                               std::to_string(keys_b.size()) + " 项；差异示例：" + detail + "）");
    }
    // 解析/校验 sr/version/f0（官方 UI 直接写用户选择；这里额外校验与结构一致）。
    auto inferred_a = infer_structure(a->weight, options.sr ? options.sr : declared_info(*a).sr);
    if (!inferred_a) return std::unexpected("模型 A 结构无法识别：" + inferred_a.error());
    auto resolved = resolve_info(*a, *inferred_a, options.version, options.sr, options.f0, "模型 A");
    if (!resolved) return std::unexpected(resolved.error());
    const auto [version, sr, f0] = *resolved;
    if (auto inferred_b = infer_structure(b->weight, declared_info(*b).sr); inferred_b.has_value()) {
        if (inferred_b->version != version || inferred_b->sample_rate != sr ||
            inferred_b->f0 != f0) {
            return std::unexpected(std::format(
                "模型融合失败：B 的结构与 A 不一致（B version={} sr={} f0={}，A={} sr={} f0={}）",
                inferred_b->version, inferred_b->sample_rate, inferred_b->f0, version, sr, f0));
        }
    }

    const float alpha = static_cast<float>(options.alpha);
    WeightMap merged;
    merged.reserve(a->weight.size());
    for (const auto& name : keys_a) {
        const auto& left = a->weight.at(name);
        const auto& right = b->weight.at(name);
        const bool emb_g = name == "emb_g.weight";
        if (emb_g && !same_shape(left, right)) {
            const int64_t rows = std::min(left.size(0), right.size(0));
            auto left_rows = left.narrow(0, 0, rows).to(torch::kFloat32);
            auto right_rows = right.narrow(0, 0, rows).to(torch::kFloat32);
            merged.emplace(name,
                           (left_rows * alpha + right_rows * (1.0F - alpha))
                               .to(torch::kHalf)
                               .contiguous());
            continue;
        }
        if (!same_shape(left, right)) {
            return std::unexpected("模型融合失败：张量 " + name + " 形状不一致（A " +
                                   shape_text(left) + "，B " + shape_text(right) + "）");
        }
        auto left_float = left.to(torch::kFloat32);
        auto right_float = right.to(torch::kFloat32);
        merged.emplace(name, (left_float * alpha + right_float * (1.0F - alpha))
                                  .to(torch::kHalf)
                                  .contiguous());
    }

    std::optional<Value> speaker_info;
    if (a->speaker_info.has_value() && b->speaker_info.has_value()) {
        const Value normalized_a = normalize_speaker_value(*a->speaker_info);
        const Value normalized_b = normalize_speaker_value(*b->speaker_info);
        if (!normalized_a.as_sequence().empty() && normalized_a.debug() == normalized_b.debug()) {
            speaker_info = normalized_a;
        }
    }

    WritableCheckpoint payload;
    payload.weight = std::move(merged);
    payload.config = a->config;
    payload.info = options.info;
    payload.version = version;
    payload.sr = sr;
    payload.f0 = f0;
    payload.sr_override = Value::string(official_sr_tag(sr));
    payload.speaker_info = std::move(speaker_info);
    if (!out_path.parent_path().empty()) {
        std::filesystem::create_directories(out_path.parent_path(), error);
    }
    return commit_model(out_path, options.force, options.stop, [&](const auto& temporary) {
        return save_checkpoint(temporary, payload);
    });
}

std::expected<void, std::string> extract_small_model(const std::filesystem::path& model_path,
                                                     const std::filesystem::path& out_path,
                                                     const ExtractOptions& options) {
    std::error_code error;
    if (std::filesystem::exists(out_path, error) && !options.force) {
        return std::unexpected("输出已存在（用 --force 覆盖）：" + out_path.string());
    }
    auto model = load_model_weights(model_path);
    if (!model) return std::unexpected(model.error());
    auto inferred = infer_structure(model->weight, options.sr ? options.sr : declared_info(*model).sr);
    if (!inferred) return std::unexpected(inferred.error());
    auto resolved =
        resolve_info(*model, *inferred, options.version, options.sr, options.f0, "模型");
    if (!resolved) return std::unexpected(resolved.error());
    const auto [version, sr, f0] = *resolved;
    auto config = official_inference_config(sr, version);
    if (!config) return std::unexpected(config.error());

    WeightMap weight;
    weight.reserve(model->weight.size());
    for (const auto& [name, tensor] : model->weight) {
        if (name.rfind("enc_q", 0) == 0) continue;
        torch::Tensor output = tensor.detach().to(torch::kCPU);
        output = options.half ? output.to(torch::kHalf) : output.to(torch::kFloat32);
        weight.emplace(name, output.contiguous());
    }
    if (weight.empty()) {
        return std::unexpected("提取小模型失败：输入没有可用的生成器权重");
    }

    std::optional<Value> speaker_info;
    if (auto sibling = sibling_speaker_info(model_path); sibling.has_value()) {
        Value normalized = normalize_speaker_value(*sibling);
        if (!normalized.as_sequence().empty()) {
            speaker_info = std::move(normalized);
        }
    }

    WritableCheckpoint payload;
    payload.weight = std::move(weight);
    payload.config = std::move(*config);
    payload.info = options.info;
    payload.version = version;
    payload.sr = sr;
    payload.f0 = f0;
    payload.sr_override = Value::string(official_sr_tag(sr));
    payload.speaker_info = std::move(speaker_info);
    if (!out_path.parent_path().empty()) {
        std::filesystem::create_directories(out_path.parent_path(), error);
    }
    return commit_model(out_path, options.force, options.stop, [&](const auto& temporary) {
        return save_checkpoint(temporary, payload);
    });
}

}  // namespace rvc::io
} // extern "C++"
