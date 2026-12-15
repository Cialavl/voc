// RVC 数据集清单（manifest / multispeaker_manifest / stage record）的 JSON 编解码器。
//
// 层次（R19）：这是序列化适配器，不是训练业务规则。源码放在 models/torch/rvc/common/src/io/，
// 由独立目标 voc_rvc_manifest 拥有（Boost.JSON 只在本文件与 voc_json 里出现），使
// code/backend/training/ 目录满足“训练层不直接包含 LibTorch/ATen/c10/Boost”的约束；
// 训练业务只通过模块 voc.data.rvc_manifest 的接口（compute/rvc/manifest.ixx）使用清单。
// 迁移前本文件位于 training/torch/rvc/common/，训练的 CD 目标并没有链接 Boost。
module;
#include <boost/json.hpp>
#include <cstdint>

module voc.data.rvc_manifest;
import std;
import rvc.train;
import rvc.core;

extern "C++" {
namespace rvc::train {
namespace {
namespace json = boost::json;

std::string to_utf8(const std::filesystem::path& path) {
    const auto text = path.u8string();
    return std::string(reinterpret_cast<const char*>(text.data()), text.size());
}

bool valid_output_key(std::string_view key) {
    return !key.empty() && key != "." && key != ".." &&
           key.find_first_of("/\\:*?\"<>|") == std::string_view::npos &&
           std::none_of(key.begin(), key.end(), [](unsigned char c) { return c < 0x20; });
}

} // namespace

std::expected<void, std::string> write_manifest(const std::filesystem::path& path,
                                                const Manifest& manifest, bool preprocessed) {
    try {
        json::object root;
        root["format"] = json::value(preprocessed ? "rvc_preprocessed_dataset" : "rvc_train_dataset");
        root["version"] = json::value(1);
        if (manifest.has_training_mute) root["training_mute"] = true;
        root["sample_rate"] = json::value(static_cast<int64_t>(manifest.sample_rate));
        root["if_f0"] = json::value(manifest.if_f0);
        if (manifest.if_f0) root["f0_method"] = json::value(manifest.f0_method);
        root["feature_version"] = json::value(manifest.feature_version);
        root["hubert_dim"] = json::value(manifest.hubert_dim);
        if (manifest.mel) {
            json::object mel;
            mel["n_fft"] = json::value(manifest.mel->n_fft);
            mel["hop_length"] = json::value(manifest.mel->hop_length);
            mel["win_length"] = json::value(manifest.mel->win_length);
            mel["n_mels"] = json::value(manifest.mel->n_mels);
            mel["fmin"] = json::value(manifest.mel->fmin);
            mel["fmax"] = json::value(manifest.mel->fmax);
            mel["center"] = json::value(manifest.mel->center);
            root["mel"] = json::value(std::move(mel));
        }
        root["highpass"] = json::value(manifest.highpass);
        root["normalize"] = json::value(manifest.normalize);
        root["official_slicer"] = json::value(manifest.official_slicer);
        root["official_per_seconds"] = json::value(manifest.official_per_seconds);
        root["official_overlap_seconds"] = json::value(manifest.official_overlap_seconds);
        root["official_tail_seconds"] = json::value(manifest.official_tail_seconds);
        if (manifest.multispeaker) {
            root["multispeaker"] = json::value(true);
            json::array speakers;
            for (const auto& speaker : manifest.speakers) {
                json::object item;
                item["id"] = json::value(speaker.id);
                item["name"] = json::value(speaker.name);
                speakers.push_back(json::value(std::move(item)));
            }
            root["speakers"] = json::value(std::move(speakers));
        }
        json::array samples;
        for (const auto& entry : manifest.samples) {
            json::object item;
            item["feats"] = json::value(entry.feats);
            item["src"] = json::value(entry.src);
            item["duration"] = json::value(entry.duration);
            item["rms"] = json::value(entry.rms);
            item["hubert_frames"] = json::value(entry.hubert_frames);
            item["spec_frames"] = json::value(entry.spec_frames);
            if (manifest.multispeaker || entry.speaker_id != 0) {
                item["speaker_id"] = json::value(entry.speaker_id);
            }
            json::array audio_shape;
            for (const auto dimension : entry.audio_shape) {
                audio_shape.push_back(json::value(dimension));
            }
            item["audio_shape"] = json::value(std::move(audio_shape));
            if (preprocessed || entry.repeat > 1) {
                // 训练按 repeat 展开；建索引只读第一次出现的特征。
                item["chunk_index"] = json::value(entry.chunk_index);
                item["repeat_index"] = json::value(entry.repeat_index);
                item["repeat"] = json::value(entry.repeat);
                if (!entry.output_key.empty()) {
                    item["output_key"] = json::value(entry.output_key);
                }
            }
            samples.push_back(json::value(std::move(item)));
        }
        root["samples"] = json::value(std::move(samples));
        std::ofstream stream(path, std::ios::binary | std::ios::trunc);
        if (!stream) {
            return std::unexpected("无法写入 manifest：" + to_utf8(path));
        }
        const std::string text = json::serialize(root);
        stream.write(text.data(), static_cast<std::streamsize>(text.size()));
        if (!stream) {
            return std::unexpected("写入 manifest 失败：" + to_utf8(path));
        }
        return {};
    } catch (const std::exception& error) {
        return std::unexpected(std::string{"写入 manifest 失败："} + error.what());
    }
}

namespace {
const json::value& require_field(const json::object& object, std::string_view key) {
    const json::value* found = object.if_contains(key);
    if (found == nullptr) {
        throw std::runtime_error("manifest 缺少字段：" + std::string{key});
    }
    return *found;
}

int64_t json_int(const json::object& object, std::string_view key) {
    const json::value& value = require_field(object, key);
    if (!value.is_int64() && !value.is_uint64()) {
        throw std::runtime_error("manifest 字段不是整数：" + std::string{key});
    }
    return value.to_number<int64_t>();
}

double json_double(const json::object& object, std::string_view key) {
    const json::value& value = require_field(object, key);
    if (value.is_double()) {
        return value.to_number<double>();
    }
    return static_cast<double>(json_int(object, key));
}

bool json_bool(const json::object& object, std::string_view key) {
    const json::value& value = require_field(object, key);
    if (!value.is_bool()) {
        throw std::runtime_error("manifest 字段不是 bool：" + std::string{key});
    }
    return value.as_bool();
}

std::string json_string(const json::object& object, std::string_view key) {
    const json::value& value = require_field(object, key);
    if (!value.is_string()) {
        throw std::runtime_error("manifest 字段不是字符串：" + std::string{key});
    }
    return std::string{value.as_string().c_str()};
}

} // namespace

std::expected<Manifest, std::string> read_manifest(const std::filesystem::path& path, bool preprocessed) {
    try {
        std::ifstream stream(path, std::ios::binary);
        if (!stream) {
            return std::unexpected("无法打开 manifest：" + to_utf8(path));
        }
        const std::string text((std::istreambuf_iterator<char>(stream)),
                               std::istreambuf_iterator<char>());
        const json::value root_value = json::parse(text);
        if (!root_value.is_object()) {
            return std::unexpected("manifest 根节点不是对象：" + to_utf8(path));
        }
        const json::object& root = root_value.as_object();
        if (json_string(root, "format") != (preprocessed ? "rvc_preprocessed_dataset" : "rvc_train_dataset")) {
            return std::unexpected("不是 rvc_train_dataset 的 manifest：" + to_utf8(path));
        }
        if (json_int(root, "version") != 1) {
            return std::unexpected("不支持的 manifest 版本：" + to_utf8(path));
        }
        Manifest manifest;
        manifest.sample_rate = static_cast<int>(json_int(root, "sample_rate"));
        if (const auto* mute = root.if_contains("training_mute"))
            manifest.has_training_mute = mute->as_bool();
        manifest.if_f0 = json_bool(root, "if_f0");
        if (root.if_contains("f0_method")) manifest.f0_method = json_string(root, "f0_method");
        manifest.feature_version = json_string(root, "feature_version");
        manifest.hubert_dim = json_int(root, "hubert_dim");
        if (const json::value* value = root.if_contains("mel"); value != nullptr) {
            if (!value->is_object()) {
                return std::unexpected("manifest 字段不是对象：mel");
            }
            const json::object& mel = value->as_object();
            MelManifest parsed;
            parsed.n_fft = json_int(mel, "n_fft");
            parsed.hop_length = json_int(mel, "hop_length");
            parsed.win_length = json_int(mel, "win_length");
            parsed.n_mels = json_int(mel, "n_mels");
            parsed.fmin = json_double(mel, "fmin");
            parsed.fmax = json_double(mel, "fmax");
            parsed.center = json_bool(mel, "center");
            manifest.mel = parsed;
        }
        if (const json::value* value = root.if_contains("highpass"); value != nullptr) {
            manifest.highpass = value->is_bool() ? value->as_bool() : true;
        }
        if (const json::value* value = root.if_contains("normalize"); value != nullptr) {
            manifest.normalize = value->is_bool() ? value->as_bool() : true;
        }
        if (const json::value* value = root.if_contains("official_slicer"); value != nullptr) {
            manifest.official_slicer = value->is_bool() ? value->as_bool() : false;
        }
        const auto read_optional_double = [&root](std::string_view key, double fallback) {
            const json::value* value = root.if_contains(key);
            if (value == nullptr) {
                return fallback;
            }
            if (value->is_double()) {
                return value->to_number<double>();
            }
            if (value->is_int64() || value->is_uint64()) {
                return static_cast<double>(value->to_number<int64_t>());
            }
            return fallback;
        };
        manifest.official_per_seconds = read_optional_double("official_per_seconds", 3.7);
        manifest.official_overlap_seconds = read_optional_double("official_overlap_seconds", 0.3);
        manifest.official_tail_seconds = read_optional_double("official_tail_seconds", 4.0);
        if (const json::value* value = root.if_contains("multispeaker"); value != nullptr) {
            manifest.multispeaker = value->is_bool() && value->as_bool();
        }
        if (const json::value* value = root.if_contains("speakers"); value != nullptr && value->is_array()) {
            for (const auto& item : value->as_array()) {
                if (!item.is_object()) {
                    throw std::runtime_error("manifest speakers 元素不是对象");
                }
                const json::object& object = item.as_object();
                SpeakerInfo speaker;
                speaker.id = json_int(object, "id");
                speaker.name = json_string(object, "name");
                manifest.speakers.push_back(std::move(speaker));
            }
            std::sort(manifest.speakers.begin(), manifest.speakers.end(),
                      [](const SpeakerInfo& a, const SpeakerInfo& b) { return a.id < b.id; });
        }
        const auto& samples = require_field(root, "samples").as_array();
        manifest.samples.reserve(samples.size());
        for (const auto& item : samples) {
            if (!item.is_object()) {
                return std::unexpected("manifest samples 元素不是对象");
            }
            const json::object& object = item.as_object();
            ManifestEntry entry;
            entry.feats = json_string(object, "feats");
            entry.src = json_string(object, "src");
            entry.duration = json_double(object, "duration");
            entry.hubert_frames = json_int(object, "hubert_frames");
            entry.spec_frames = json_int(object, "spec_frames");
            if (const json::value* value = object.if_contains("speaker_id"); value != nullptr) {
                if (!value->is_int64() && !value->is_uint64()) {
                    throw std::runtime_error("manifest 字段不是整数：speaker_id");
                }
                entry.speaker_id = value->to_number<int64_t>();
            }
            // 旧 manifest 没有 rms 字段（M-T6 之前生成），按 0 兼容读取。
            if (const json::value* value = object.if_contains("rms"); value != nullptr) {
                entry.rms = value->is_double() ? value->to_number<double>()
                                               : static_cast<double>(json_double(object, "rms"));
            }
            // T-6b：旧 manifest 没有 audio_shape，视为“没有存波形”。
            if (const json::value* value = object.if_contains("audio_shape"); value != nullptr) {
                if (!value->is_array()) {
                    throw std::runtime_error("manifest 字段不是数组：audio_shape");
                }
                for (const auto& dimension : value->as_array()) {
                    entry.audio_shape.push_back(dimension.to_number<int64_t>());
                }
            }
            // 旧清单缺少定位信息时保持原有的读法。
            const auto read_optional_int = [&object](std::string_view key, int64_t fallback) {
                const json::value* value = object.if_contains(key);
                if (value == nullptr) return fallback;
                if (value->is_int64() || value->is_uint64()) return value->to_number<int64_t>();
                return fallback;
            };
            entry.chunk_index = read_optional_int("chunk_index", 0);
            entry.repeat_index = read_optional_int("repeat_index", 0);
            entry.repeat = read_optional_int("repeat", 1);
            if (const json::value* value = object.if_contains("output_key");
                value != nullptr && value->is_string()) {
                entry.output_key = std::string{value->as_string().c_str()};
            }
            manifest.samples.push_back(std::move(entry));
        }
        return manifest;
    } catch (const std::exception& error) {
        return std::unexpected("读取 manifest 失败（" + to_utf8(path) + "）：" + error.what());
    }
}

std::expected<void, std::string> write_multispeaker_manifest(const std::string& path,
                                                             const MultispeakerManifest& manifest) {
    std::filesystem::path temporary;
    try {
        if (manifest.entries.empty()) {
            return std::unexpected("multispeaker_manifest: entries 为空");
        }
        std::map<int64_t, std::string> names_by_id;
        for (const auto& speaker : manifest.speakers) {
            if (speaker.id < 0 || speaker.id > 109 || speaker.name.empty()) {
                return std::unexpected(std::format("multispeaker_manifest: speakers 非法（id={}）",
                                                   speaker.id));
            }
            if (!names_by_id.emplace(speaker.id, speaker.name).second) {
                return std::unexpected(std::format("multispeaker_manifest: speaker id 重复（{}）",
                                                   speaker.id));
            }
        }
        json::object root;
        root["version"] = json::value(1);
        root["source"] = json::value(manifest.rows.empty() ? "folder_scan" : "helper");
        root["root"] = json::value(manifest.root);
        if (!manifest.rows.empty()) {
            json::array rows;
            for (const auto& row : manifest.rows) {
                json::object item;
                item["path"] = row.path;
                item["speaker_name"] = row.speaker_name;
                item["speaker_id"] = row.speaker_id;
                item["repeat"] = row.repeat;
                rows.push_back(std::move(item));
            }
            root["rows"] = std::move(rows);
        }
        json::array speakers;
        for (const auto& speaker : manifest.speakers) {
            json::object item;
            item["id"] = json::value(speaker.id);
            item["name"] = json::value(speaker.name);
            speakers.push_back(json::value(std::move(item)));
        }
        root["speakers"] = json::value(std::move(speakers));
        json::array entries;
        for (const auto& entry : manifest.entries) {
            const auto found = names_by_id.find(entry.speaker_id);
            if (found == names_by_id.end()) {
                return std::unexpected(
                    std::format("multispeaker_manifest: entry 的 speaker_id={} 未声明",
                                entry.speaker_id));
            }
            if (entry.repeat < 1 || !valid_output_key(entry.output_key)) {
                return std::unexpected(std::format(
                    "multispeaker_manifest: entry 非法（path={}）", entry.path));
            }
            json::object item;
            item["path"] = json::value(entry.path);
            item["speaker_name"] = json::value(found->second);
            item["speaker_id"] = json::value(entry.speaker_id);
            item["repeat"] = json::value(entry.repeat);
            item["output_key"] = json::value(entry.output_key);
            entries.push_back(json::value(std::move(item)));
        }
        root["entries"] = json::value(std::move(entries));
        const auto path_value = rvc::core::utf8_path(path);
        if (!path_value.parent_path().empty()) {
            std::filesystem::create_directories(path_value.parent_path());
        }
        const std::string text = json::serialize(root);
        temporary = path_value;
        temporary += ".tmp." + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
        std::ofstream stream;
        stream.exceptions(std::ios::badbit | std::ios::failbit);
        stream.open(temporary, std::ios::binary | std::ios::trunc);
        stream.write(text.data(), static_cast<std::streamsize>(text.size()));
        stream.close();
        std::filesystem::rename(temporary, path_value);
        return {};
    } catch (const std::exception& exception) {
        if (!temporary.empty()) {
            std::error_code error;
            std::filesystem::remove(temporary, error);
        }
        return std::unexpected("写入 multispeaker_manifest 失败（" + path + "）：" + exception.what());
    }
}

std::expected<MultispeakerManifest, std::string> read_multispeaker_manifest(const std::string& path) {
    try {
        std::ifstream stream(rvc::core::utf8_path(path), std::ios::binary);
        if (!stream) {
            return std::unexpected("无法打开 multispeaker_manifest：" + path);
        }
        const std::string text((std::istreambuf_iterator<char>(stream)),
                               std::istreambuf_iterator<char>());
        const json::value root_value = json::parse(text);
        if (!root_value.is_object()) {
            return std::unexpected("multispeaker_manifest 根节点不是对象：" + path);
        }
        const json::object& root = root_value.as_object();
        if (json_int(root, "version") != 1) {
            return std::unexpected("不支持的 multispeaker_manifest 版本：" + path);
        }
        MultispeakerManifest manifest;
        if (const json::value* value = root.if_contains("root"); value != nullptr && value->is_string()) {
            manifest.root = std::string{value->as_string().c_str()};
        }
        if (const auto* rows = root.if_contains("rows")) {
            for (const auto& row : rows->as_array()) {
                const auto& item = row.as_object();
                manifest.rows.push_back({json_string(item, "path"), json_string(item, "speaker_name"),
                                         json_int(item, "speaker_id"), json_int(item, "repeat")});
            }
        }
        std::map<int64_t, std::string> names_by_id;
        std::unordered_map<std::string, bool> seen_keys;
        const auto& entries = require_field(root, "entries").as_array();
        for (const auto& item : entries) {
            if (!item.is_object()) {
                return std::unexpected("multispeaker_manifest entries 元素不是对象");
            }
            const json::object& object = item.as_object();
            MultispeakerEntry entry;
            entry.path = json_string(object, "path");
            const std::string speaker_name = json_string(object, "speaker_name");
            entry.speaker_id = json_int(object, "speaker_id");
            entry.repeat = json_int(object, "repeat");
            entry.output_key = json_string(object, "output_key");
            const bool inconsistent = names_by_id.contains(entry.speaker_id) &&
                                      names_by_id[entry.speaker_id] != speaker_name;
            if (!valid_speaker_name(speaker_name) || entry.speaker_id < 0 || entry.speaker_id >= kOfficialSpkEmbedDim ||
                entry.repeat < 1 || !valid_output_key(entry.output_key) || inconsistent) {
                return std::unexpected(
                    std::format("multispeaker_manifest 包含无效条目：{}", entry.path));
            }
            if (!seen_keys.emplace(entry.output_key, true).second) {
                return std::unexpected(
                    std::format("multispeaker_manifest 存在重复输出标识：{}", entry.output_key));
            }
            std::error_code error;
            if (!std::filesystem::is_regular_file(rvc::core::utf8_path(entry.path), error)) {
                return std::unexpected(
                    std::format("multispeaker_manifest 条目指向的文件不存在：{}", entry.path));
            }
            names_by_id[entry.speaker_id] = speaker_name;
            manifest.entries.push_back(std::move(entry));
        }
        if (manifest.entries.empty()) {
            return std::unexpected("multispeaker_manifest 没有有效条目：" + path);
        }
        for (const auto& [id, name] : names_by_id) {
            manifest.speakers.push_back(SpeakerInfo{id, name});
        }
        return manifest;
    } catch (const std::exception& exception) {
        return std::unexpected(std::string{"读取 multispeaker_manifest 失败（" + path + "）："} +
                               exception.what());
    }
}

StageRecord read_stage_record(const std::filesystem::path& directory) {
    const auto file = directory / kStageRecord;
    if (!std::filesystem::exists(file)) return {};
    std::ifstream input(file, std::ios::binary);
    const auto root = json::parse(std::string(std::istreambuf_iterator<char>(input), {}));
    const auto& fields = root.as_object();
    StageRecord record;
    if (const auto* combined = fields.if_contains("combined")) record.combined = combined->as_bool();
    for (const auto& item : fields) {
        if (item.key() == "combined") continue;
        if (!item.value().is_string()) {
            if (item.key() == "stage" || item.key() == "revision" || item.key() == "preprocessed" ||
                item.key() == "feature_version" || item.key() == "f0_method" ||
                item.key() == "hubert" || item.key() == "pitch")
                throw std::runtime_error("manifest 字段不是字符串：" + std::string(item.key()));
            continue;
        }
        record.fields.emplace(std::string(item.key()), std::string(item.value().as_string()));
    }
    return record;
}

void write_stage_record(const std::filesystem::path& directory, const StageRecord& record) {
    json::object fields;
    for (const auto& [key, value] : record.fields) fields[key] = value;
    if (record.combined) fields["combined"] = true;
    std::ofstream file;
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.open(directory / kStageRecord, std::ios::binary);
    file << json::serialize(fields);
    file.close();
}
} // namespace rvc::train
}
