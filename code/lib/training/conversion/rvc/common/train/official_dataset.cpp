#include "rvc/train/official_dataset.hpp"

#include "rvc/core/audio.hpp"
#include "rvc/core/utf8_path.hpp"
#include "rvc/train/npy.hpp"

#include <boost/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rvc::train {
namespace {

using torch::Tensor;

namespace json = boost::json;

constexpr int kLogWarn = 1;
constexpr int kLogInfo = 2;

std::string to_utf8(const std::filesystem::path& path) {
    const auto text = path.u8string();
    return std::string(reinterpret_cast<const char*>(text.data()), text.size());
}

std::string trim(std::string_view text) {
    size_t begin = 0;
    size_t end = text.size();
    const auto is_space = [](char character) {
        return character == ' ' || character == '\t' || character == '\r' || character == '\n';
    };
    while (begin < end && is_space(text[begin])) {
        ++begin;
    }
    while (end > begin && is_space(text[end - 1])) {
        --end;
    }
    return std::string{text.substr(begin, end - begin)};
}

std::vector<std::string> split_by_pipe(const std::string& line) {
    std::vector<std::string> fields;
    size_t begin = 0;
    while (true) {
        const auto position = line.find('|', begin);
        if (position == std::string::npos) {
            fields.push_back(line.substr(begin));
            break;
        }
        fields.push_back(line.substr(begin, position - begin));
        begin = position + 1;
    }
    return fields;
}

std::expected<std::string, std::string> read_text_file(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        return std::unexpected("无法打开文件：" + to_utf8(path));
    }
    std::string text((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
    // 官方 tools/file_io.read_text 会吃掉 UTF-8 BOM。
    if (text.size() >= 3 && static_cast<unsigned char>(text[0]) == 0xEF &&
        static_cast<unsigned char>(text[1]) == 0xBB &&
        static_cast<unsigned char>(text[2]) == 0xBF) {
        text.erase(0, 3);
    }
    return text;
}

bool parse_integer(const std::string& text, int64_t* value) {
    if (text.empty()) {
        return false;
    }
    try {
        size_t consumed = 0;
        const int64_t parsed = std::stoll(text, &consumed);
        if (consumed != text.size()) {
            return false;
        }
        *value = parsed;
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

/// 官方 webui.py:1218-1237 的路径双写：每个反斜杠变成两个（读侧原样使用，Windows 接受）。
std::string escape_windows_path(const std::string& path) {
    std::string escaped;
    escaped.reserve(path.size() + 8);
    for (const char character : path) {
        if (character == '\\') {
            escaped.push_back('\\');
            escaped.push_back('\\');
        } else {
            escaped.push_back(character);
        }
    }
    return escaped;
}

std::string layout_path_root(const OfficialLayoutOptions& options) {
    return options.filelist_root.empty() ? options.experiment_dir : options.filelist_root;
}

std::string absolute_path_text(const std::filesystem::path& path) {
    std::error_code error;
    auto absolute = std::filesystem::absolute(path, error);
    if (error) {
        absolute = path;
    }
    return to_utf8(absolute.lexically_normal());
}

/// 校验产物文件名主体（官方 name = 0_gt_wavs 里的文件名去扩展名，不含路径分隔符）。
bool valid_artifact_name(const std::string& name) {
    if (name.empty() || name == "." || name == "..") {
        return false;
    }
    return name.find_first_of("\\/:*?\"<>|") == std::string::npos;
}

void write_u16(std::ofstream& stream, uint16_t value) {
    const uint8_t bytes[2] = {static_cast<uint8_t>(value & 0xFFU),
                              static_cast<uint8_t>((value >> 8U) & 0xFFU)};
    stream.write(reinterpret_cast<const char*>(bytes), 2);
}

void write_u32(std::ofstream& stream, uint32_t value) {
    const uint8_t bytes[4] = {static_cast<uint8_t>(value & 0xFFU),
                              static_cast<uint8_t>((value >> 8U) & 0xFFU),
                              static_cast<uint8_t>((value >> 16U) & 0xFFU),
                              static_cast<uint8_t>((value >> 24U) & 0xFFU)};
    stream.write(reinterpret_cast<const char*>(bytes), 4);
}

// ----------------------------------------------------------------------------
// 轻量 multispeaker_manifest 读取（train_index.py:91-103 只读 output_key/speaker_id，
// 不校验音频文件是否存在；dataset.hpp 的 read_multispeaker_manifest 会校验音频存在，这里不用它）
// ----------------------------------------------------------------------------
std::map<std::string, int64_t> read_manifest_key_to_speaker(const std::string& path) {
    std::map<std::string, int64_t> mapping;
    const auto text = read_text_file(rvc::core::utf8_path(path));
    if (!text) {
        return mapping;
    }
    try {
        const json::value root = json::parse(*text);
        if (!root.is_object()) {
            return mapping;
        }
        const auto* entries = root.as_object().if_contains("entries");
        if (entries == nullptr || !entries->is_array()) {
            return mapping;
        }
        for (const auto& item : entries->as_array()) {
            if (!item.is_object()) {
                continue;
            }
            const auto& object = item.as_object();
            const auto* key = object.if_contains("output_key");
            const auto* speaker = object.if_contains("speaker_id");
            if (key == nullptr || speaker == nullptr || !key->is_string() ||
                (!speaker->is_int64() && !speaker->is_uint64())) {
                continue;
            }
            mapping[std::string{key->as_string().c_str()}] = speaker->to_number<int64_t>();
        }
    } catch (const std::exception&) {
        mapping.clear();
    }
    return mapping;
}

// ----------------------------------------------------------------------------
// config.json 生成（webui.py:1282-1307）
// ----------------------------------------------------------------------------
std::expected<void, std::string> write_config_json(const OfficialLayoutOptions& options,
                                                   const std::filesystem::path& path) {
    if (options.config_template.empty()) {
        return {};
    }
    const auto template_text = read_text_file(rvc::core::utf8_path(options.config_template));
    if (!template_text) {
        return std::unexpected("读取 config 模板失败：" + template_text.error());
    }
    try {
        json::value root = json::parse(*template_text);
        if (!root.is_object()) {
            return std::unexpected("config 模板不是 JSON 对象：" + options.config_template);
        }
        auto& object = root.as_object();
        if (options.multispeaker) {
            auto* model = object.if_contains("model");
            if (model == nullptr || !model->is_object()) {
                return std::unexpected("config 模板缺少 model 对象：" + options.config_template);
            }
            model->as_object()["spk_embed_dim"] =
                json::value(static_cast<int64_t>(kOfficialSpkEmbedDim));
            json::array speaker_info;
            auto speakers = options.speakers;
            std::sort(speakers.begin(), speakers.end(),
                      [](const SpeakerInfo& left, const SpeakerInfo& right) {
                          return left.id < right.id;
                      });
            for (const auto& speaker : speakers) {
                json::object item;
                item["id"] = json::value(speaker.id);
                item["name"] = json::value(speaker.name);
                speaker_info.push_back(json::value(std::move(item)));
            }
            object["speaker_info"] = json::value(std::move(speaker_info));
        } else {
            object.erase("speaker_info");
        }
        std::ofstream stream(path, std::ios::binary | std::ios::trunc);
        if (!stream) {
            return std::unexpected("无法写入 config.json：" + to_utf8(path));
        }
        const std::string text = json::serialize(root);
        stream.write(text.data(), static_cast<std::streamsize>(text.size()));
        if (!stream) {
            return std::unexpected("写入 config.json 失败：" + to_utf8(path));
        }
        return {};
    } catch (const std::exception& error) {
        return std::unexpected(std::string{"生成 config.json 失败："} + error.what());
    }
}

}  // namespace

// ============================================================================
// filelist.txt
// ============================================================================

std::expected<OfficialFilelist, std::string> read_official_filelist(const std::string& path) {
    try {
        const auto text = read_text_file(rvc::core::utf8_path(path));
        if (!text) {
            return std::unexpected(text.error());
        }
        OfficialFilelist list;
        list.path = path;
        std::vector<std::string> lines;
        size_t begin = 0;
        while (begin <= text->size()) {
            const auto position = text->find('\n', begin);
            const std::string raw = position == std::string::npos
                                        ? text->substr(begin)
                                        : text->substr(begin, position - begin);
            begin = position == std::string::npos ? text->size() + 1 : position + 1;
            std::string line = trim(raw);
            if (line.empty()) {
                continue;
            }
            lines.push_back(std::move(line));
        }
        if (lines.empty()) {
            return std::unexpected("filelist 为空：" + path);
        }
        std::optional<size_t> expected_fields;
        std::map<int64_t, std::string> names_by_id;
        for (size_t index = 0; index < lines.size(); ++index) {
            auto fields = split_by_pipe(lines[index]);
            if (!expected_fields) {
                expected_fields = fields.size();
                if (*expected_fields != 3 && *expected_fields != 4 && *expected_fields != 5 &&
                    *expected_fields != 6) {
                    return std::unexpected(std::format(
                        "filelist 第 {} 行字段数为 {}（官方只接受 3/4/5/6：不带 f0=3[+1 多说话人]，"
                        "带 f0=5[+1]）：{}",
                        index + 1, fields.size(), path));
                }
            } else if (fields.size() != *expected_fields) {
                return std::unexpected(std::format(
                    "filelist 第 {} 行字段数为 {}，与第 1 行的 {} 不一致：{}", index + 1,
                    fields.size(), *expected_fields, path));
            }
            OfficialFilelistEntry entry;
            const size_t count = fields.size();
            const bool with_f0 = count >= 5;
            const bool with_name = count == 4 || count == 6;
            entry.wav = fields[0];
            entry.hubert = fields[1];
            if (with_f0) {
                entry.f0 = fields[2];
                entry.f0nsf = fields[3];
            }
            const size_t sid_index = with_f0 ? 4 : 2;
            if (!parse_integer(fields[sid_index], &entry.speaker_id)) {
                return std::unexpected(
                    std::format("filelist 第 {} 行的说话人 id 不是整数：{}", index + 1,
                                fields[sid_index]));
            }
            if (entry.speaker_id < 0) {
                return std::unexpected(
                    std::format("filelist 第 {} 行的说话人 id 为负数：{}", index + 1,
                                entry.speaker_id));
            }
            if (entry.wav.empty() || entry.hubert.empty() ||
                (with_f0 && (entry.f0.empty() || entry.f0nsf.empty()))) {
                return std::unexpected(
                    std::format("filelist 第 {} 行有空路径字段：{}", index + 1, path));
            }
            if (with_name) {
                entry.speaker_name = fields[sid_index + 1];
                if (entry.speaker_name.empty()) {
                    return std::unexpected(
                        std::format("filelist 第 {} 行说话人名称为空：{}", index + 1, path));
                }
                const auto found = names_by_id.find(entry.speaker_id);
                if (found != names_by_id.end() && found->second != entry.speaker_name) {
                    return std::unexpected(std::format(
                        "filelist 同一个说话人 id={} 出现多个名称（{} / {}）：{}",
                        entry.speaker_id, found->second, entry.speaker_name, path));
                }
                names_by_id[entry.speaker_id] = entry.speaker_name;
            }
            list.entries.push_back(std::move(entry));
        }
        if (!expected_fields) {
            return std::unexpected("filelist 没有有效记录：" + path);
        }
        list.if_f0 = *expected_fields >= 5;
        list.multispeaker = *expected_fields == 4 || *expected_fields == 6;
        if (list.multispeaker) {
            for (const auto& [id, name] : names_by_id) {
                list.speakers.push_back(SpeakerInfo{id, name});
            }
            std::sort(list.speakers.begin(), list.speakers.end(),
                      [](const SpeakerInfo& left, const SpeakerInfo& right) {
                          return left.id < right.id;
                      });
        }
        return list;
    } catch (const std::exception& error) {
        return std::unexpected(std::string{"读取官方 filelist 失败（"} + path + "）：" + error.what());
    }
}

std::expected<void, std::string> write_official_filelist(const std::string& path,
                                                        const OfficialFilelist& list) {
    try {
        if (list.entries.empty()) {
            return std::unexpected("write_official_filelist: entries 为空");
        }
        const size_t expected = list.if_f0 ? (list.multispeaker ? 6U : 5U)
                                           : (list.multispeaker ? 4U : 3U);
        std::vector<std::string> lines;
        lines.reserve(list.entries.size());
        std::map<int64_t, std::string> names_by_id;
        for (const auto& entry : list.entries) {
            std::string line;
            const auto append = [&line](const std::string& value) {
                if (!line.empty()) {
                    line.push_back('|');
                }
                line += value;
            };
            append(escape_windows_path(entry.wav));
            append(escape_windows_path(entry.hubert));
            if (list.if_f0) {
                append(escape_windows_path(entry.f0));
                append(escape_windows_path(entry.f0nsf));
            }
            append(std::to_string(entry.speaker_id));
            if (list.multispeaker) {
                if (entry.speaker_name.empty()) {
                    return std::unexpected("write_official_filelist: 多说话人记录缺少 speaker_name");
                }
                names_by_id[entry.speaker_id] = entry.speaker_name;
                append(entry.speaker_name);
            }
            if (split_by_pipe(line).size() != expected) {
                return std::unexpected("write_official_filelist: 记录字段数与模式不一致");
            }
            lines.push_back(std::move(line));
        }
        if (list.multispeaker != !names_by_id.empty()) {
            return std::unexpected("write_official_filelist: multispeaker 标志与记录不一致");
        }
        const auto target = rvc::core::utf8_path(path);
        if (!target.parent_path().empty()) {
            std::error_code error;
            std::filesystem::create_directories(target.parent_path(), error);
        }
        std::ofstream stream(target, std::ios::binary | std::ios::trunc);
        if (!stream) {
            return std::unexpected("无法写入 filelist：" + path);
        }
        for (size_t index = 0; index < lines.size(); ++index) {
            if (index != 0) {
                stream.put('\n');
            }
            stream.write(lines[index].data(), static_cast<std::streamsize>(lines[index].size()));
        }
        if (!stream) {
            return std::unexpected("写入 filelist 失败：" + path);
        }
        return {};
    } catch (const std::exception& error) {
        return std::unexpected(std::string{"写官方 filelist 失败（"} + path + "）：" + error.what());
    }
}

// ============================================================================
// 官方布局产物
// ============================================================================

std::expected<void, std::string> write_wav_float32(const std::string& path,
                                                   const torch::Tensor& samples,
                                                   int sample_rate) {
    try {
        if (!samples.defined() || samples.dim() != 1) {
            return std::unexpected("write_wav_float32: 需要 1D 张量");
        }
        if (sample_rate <= 0) {
            return std::unexpected("write_wav_float32: sample_rate 非法");
        }
        const auto cpu = samples.detach().to(torch::kCPU, torch::kFloat32).contiguous();
        const auto data_size = static_cast<uint64_t>(cpu.numel()) * sizeof(float);
        if (data_size > 0xFFFFFFFFULL - 44ULL) {
            return std::unexpected("write_wav_float32: 数据超过 4GiB WAV 上限");
        }
        const auto target = rvc::core::utf8_path(path);
        if (!target.parent_path().empty()) {
            std::error_code error;
            std::filesystem::create_directories(target.parent_path(), error);
        }
        std::ofstream stream(target, std::ios::binary | std::ios::trunc);
        if (!stream) {
            return std::unexpected("无法写入 WAV：" + path);
        }
        const auto write_tag = [&stream](const char* tag) {
            stream.write(tag, 4);
        };
        write_tag("RIFF");
        write_u32(stream, static_cast<uint32_t>(36ULL + data_size));
        write_tag("WAVE");
        write_tag("fmt ");
        write_u32(stream, 16);                                     // fmt chunk size
        write_u16(stream, 3);                                      // IEEE float
        write_u16(stream, 1);                                      // mono
        write_u32(stream, static_cast<uint32_t>(sample_rate));
        write_u32(stream, static_cast<uint32_t>(sample_rate) * 4U);  // byte rate
        write_u16(stream, 4);                                      // block align
        write_u16(stream, 32);                                     // bits per sample
        write_tag("data");
        write_u32(stream, static_cast<uint32_t>(data_size));
        stream.write(static_cast<const char*>(cpu.data_ptr()),
                     static_cast<std::streamsize>(data_size));
        stream.close();
        if (!stream) {
            return std::unexpected("写入 WAV 数据失败：" + path);
        }
        return {};
    } catch (const std::exception& error) {
        return std::unexpected(std::string{"写 float32 WAV 失败（"} + path + "）：" + error.what());
    }
}

struct OfficialLayoutWriter::Impl {
    OfficialLayoutOptions options;
    std::filesystem::path root;
    std::filesystem::path gt_wavs;
    std::filesystem::path wavs16k;
    std::filesystem::path f0_dir;
    std::filesystem::path f0nsf_dir;
    std::filesystem::path feature_dir;
    std::set<std::string> names;
    std::vector<OfficialFilelistEntry> entries;
    int filelist_lines = 0;
};

std::expected<std::unique_ptr<OfficialLayoutWriter>, std::string> OfficialLayoutWriter::create(
    const OfficialLayoutOptions& options) {
    try {
        if (options.experiment_dir.empty()) {
            return std::unexpected("OfficialLayoutWriter: experiment_dir 为空");
        }
        if (options.sample_rate <= 0) {
            return std::unexpected("OfficialLayoutWriter: sample_rate 非法");
        }
        if (options.version != "v1" && options.version != "v2") {
            return std::unexpected("OfficialLayoutWriter: version 只支持 v1/v2");
        }
        if (options.multispeaker && options.speakers.empty()) {
            return std::unexpected("OfficialLayoutWriter: 多说话人缺少 speakers 声明");
        }
        auto impl = std::make_unique<Impl>();
        impl->options = options;
        impl->root = rvc::core::utf8_path(options.experiment_dir);
        impl->gt_wavs = impl->root / "0_gt_wavs";
        impl->wavs16k = impl->root / "1_16k_wavs";
        impl->f0_dir = impl->root / "2a_f0";
        impl->f0nsf_dir = impl->root / "2b-f0nsf";
        impl->feature_dir = impl->root / (options.version == "v1" ? "3_feature256" : "3_feature768");
        std::error_code error;
        std::vector<std::filesystem::path> directories = {impl->gt_wavs, impl->wavs16k,
                                                          impl->feature_dir};
        if (options.if_f0) {
            // 官方 if_f0=false 时 2a_f0/2b-f0nsf 不存在；这里只在需要时创建，且不删除已有目录。
            directories.push_back(impl->f0_dir);
            directories.push_back(impl->f0nsf_dir);
        }
        for (const auto& directory : directories) {
            std::filesystem::create_directories(directory, error);
            if (error) {
                return std::unexpected("OfficialLayoutWriter: 创建目录失败 " + to_utf8(directory) +
                                       "：" + error.message());
            }
        }
        return std::unique_ptr<OfficialLayoutWriter>(new OfficialLayoutWriter(std::move(impl)));
    } catch (const std::exception& error) {
        return std::unexpected(std::string{"OfficialLayoutWriter::create 失败："} + error.what());
    }
}

OfficialLayoutWriter::OfficialLayoutWriter(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

OfficialLayoutWriter::~OfficialLayoutWriter() = default;

std::expected<void, std::string> OfficialLayoutWriter::add(const OfficialArtifact& artifact) {
    try {
        Impl& impl = *impl_;
        if (!valid_artifact_name(artifact.name)) {
            return std::unexpected("官方布局：非法 name（不能为空/含路径分隔符）：" + artifact.name);
        }
        if (!impl.names.insert(artifact.name).second) {
            return std::unexpected("官方布局：name 重复：" + artifact.name);
        }
        if (!artifact.audio.defined() || artifact.audio.dim() != 1 ||
            artifact.audio.numel() <= 0) {
            return std::unexpected("官方布局：audio 必须是 1D 非空张量（name=" + artifact.name + "）");
        }
        const auto audio = artifact.audio.detach().to(torch::kCPU, torch::kFloat32).contiguous();
        const auto wav_path = impl.gt_wavs / (artifact.name + ".wav");
        auto wav_saved = write_wav_float32(to_utf8(wav_path), audio, impl.options.sample_rate);
        if (!wav_saved) {
            return wav_saved;
        }
        Tensor audio16k;
        if (artifact.audio16k.defined() && artifact.audio16k.numel() > 0) {
            audio16k = artifact.audio16k.detach().to(torch::kCPU, torch::kFloat32).contiguous();
        } else {
            rvc::core::Audio source;
            source.sample_rate = impl.options.sample_rate;
            source.samples = audio;
            auto converted = rvc::core::resample(source, 16000);
            if (!converted) {
                return std::unexpected("官方布局：16k 重采样失败：" + converted.error());
            }
            audio16k = converted->samples.to(torch::kFloat32).contiguous();
        }
        auto wav16_saved =
            write_wav_float32(to_utf8(impl.wavs16k / (artifact.name + ".wav")), audio16k, 16000);
        if (!wav16_saved) {
            return wav16_saved;
        }
        if (!artifact.hubert.defined() || artifact.hubert.dim() != 2) {
            return std::unexpected("官方布局：hubert 必须是 2D 张量（name=" + artifact.name + "）");
        }
        auto npy_saved = write_npy(to_utf8(impl.feature_dir / (artifact.name + ".npy")),
                                   artifact.hubert);
        if (!npy_saved) {
            return npy_saved;
        }
        OfficialFilelistEntry entry;
        const auto root =
            rvc::core::utf8_path(impl.options.filelist_root.empty() ? impl.options.experiment_dir
                                                                   : impl.options.filelist_root);
        const auto relative = std::filesystem::relative(wav_path, impl.root);
        entry.wav = absolute_path_text(root / relative);
        const auto hubert_relative =
            std::filesystem::relative(impl.feature_dir / (artifact.name + ".npy"), impl.root);
        entry.hubert = absolute_path_text(root / hubert_relative);
        entry.speaker_id = artifact.speaker_id;
        entry.speaker_name = artifact.speaker_name;
        if (impl.options.if_f0) {
            if (!artifact.pitch.defined() || !artifact.f0.defined()) {
                return std::unexpected("官方布局：if_f0 需要 pitch/f0（name=" + artifact.name + "）");
            }
            const auto f0_path = impl.f0_dir / (artifact.name + ".wav.npy");
            const auto f0nsf_path = impl.f0nsf_dir / (artifact.name + ".wav.npy");
            auto pitch_saved = write_npy(to_utf8(f0_path), artifact.pitch);
            if (!pitch_saved) {
                return pitch_saved;
            }
            auto f0_saved = write_npy(to_utf8(f0nsf_path), artifact.f0);
            if (!f0_saved) {
                return f0_saved;
            }
            entry.f0 = absolute_path_text(root / std::filesystem::relative(f0_path, impl.root));
            entry.f0nsf =
                absolute_path_text(root / std::filesystem::relative(f0nsf_path, impl.root));
        }
        const int64_t repeat = std::max<int64_t>(1, artifact.repeat);
        for (int64_t index = 0; index < repeat; ++index) {
            impl.entries.push_back(entry);
        }
        impl.filelist_lines += static_cast<int>(repeat);
        return {};
    } catch (const std::exception& error) {
        return std::unexpected(std::string{"官方布局 add 失败："} + error.what());
    }
}

std::expected<OfficialLayoutSummary, std::string> OfficialLayoutWriter::finish(const std::vector<OfficialFilelistEntry>& mute) {
    try {
        Impl& impl = *impl_;
        if (impl.entries.empty()) {
            return std::unexpected("官方布局：没有写出任何 artifact");
        }
        OfficialFilelist list;
        list.if_f0 = impl.options.if_f0;
        list.multispeaker = impl.options.multispeaker;
        list.speakers = impl.options.speakers;
        list.entries = std::move(impl.entries);
        list.entries.insert(list.entries.end(), mute.begin(), mute.end());
        list.path = to_utf8(impl.root / "filelist.txt");
        auto written = write_official_filelist(list.path, list);
        if (!written) {
            return std::unexpected(written.error());
        }
        // 汇总里的路径必须是**最终发布位置**（filelist_root）：分阶段模式下产物先写在工作目录
        // （dataset.working），随后整体 rename 到目标目录；若返回工作路径，调用方 publish 后就打不开。
        const auto final_root =
            rvc::core::utf8_path(impl.options.filelist_root.empty() ? impl.options.experiment_dir
                                                                    : impl.options.filelist_root);
        OfficialLayoutSummary summary;
        summary.filelist_path = to_utf8(final_root / "filelist.txt");
        summary.artifacts = static_cast<int>(impl.names.size());
        summary.filelist_lines = static_cast<int>(list.entries.size());
        const auto config_path = impl.root / "config.json";
        auto config_written = write_config_json(impl.options, config_path);
        if (!config_written) {
            return std::unexpected(config_written.error());
        }
        if (!impl.options.config_template.empty()) {
            summary.config_path = to_utf8(final_root / "config.json");
        }
        if (!impl.options.multispeaker_manifest.empty()) {
            const auto target = impl.root / "multispeaker_manifest.json";
            std::error_code error;
            std::filesystem::copy_file(rvc::core::utf8_path(impl.options.multispeaker_manifest),
                                       target, std::filesystem::copy_options::overwrite_existing,
                                       error);
            if (error) {
                return std::unexpected("官方布局：复制 multispeaker_manifest 失败：" + error.message());
            }
            summary.multispeaker_manifest_path = to_utf8(final_root / "multispeaker_manifest.json");
        }
        return summary;
    } catch (const std::exception& error) {
        return std::unexpected(std::string{"官方布局 finish 失败："} + error.what());
    }
}

// ============================================================================
// 官方 filelist → 训练样本
// ============================================================================

OfficialSampleOptions make_official_sample_options(int sample_rate) {
    OfficialSampleOptions options;
    options.sample_rate = sample_rate;
    options.mel_params = training_mel_params_for_sample_rate(sample_rate);
    return options;
}

std::expected<Sample, std::string> load_official_sample(const OfficialFilelist& list,
                                                        size_t index,
                                                        const OfficialSampleOptions& options) {
    try {
        if (index >= list.entries.size()) {
            return std::unexpected(std::format("load_official_sample: index {} 越界（共 {} 条）", index,
                                               list.entries.size()));
        }
        const OfficialFilelistEntry& entry = list.entries[index];
        auto audio = rvc::core::load_audio(rvc::core::utf8_path(entry.wav));
        if (!audio) {
            return std::unexpected("读取 0_gt_wavs 失败：" + audio.error());
        }
        if (options.require_wav_sample_rate && audio->sample_rate != options.sample_rate) {
            return std::unexpected(std::format(
                "0_gt_wavs 采样率 {} 与目标 {} 不一致（官方 data_utils.py:99-106 会 raise）：{}",
                audio->sample_rate, options.sample_rate, entry.wav));
        }
        auto hubert = read_npy(entry.hubert);
        if (!hubert) {
            return std::unexpected(hubert.error());
        }
        if (hubert->dim() != 2 || hubert->scalar_type() != torch::kFloat32) {
            return std::unexpected("3_feature*.npy 必须是 2D float32 [T50, C]：" + entry.hubert);
        }
        if (options.hubert_dim > 0 && hubert->size(1) != options.hubert_dim) {
            return std::unexpected(std::format(
                "3_feature*.npy 列数 {} 与期望的 hubert_dim {} 不一致（v1=256/v2=768）：{}",
                hubert->size(1), options.hubert_dim, entry.hubert));
        }
        Tensor f0;
        Tensor pitch;
        Tensor pitchf;
        if (list.if_f0) {
            auto coarse = read_npy(entry.f0);
            if (!coarse) {
                return std::unexpected(coarse.error());
            }
            auto fine = read_npy(entry.f0nsf);
            if (!fine) {
                return std::unexpected(fine.error());
            }
            if (coarse->dim() != 1 || fine->dim() != 1) {
                return std::unexpected("2a_f0 / 2b-f0nsf 必须是 1D： " + entry.wav);
            }
            if (coarse->numel() != fine->numel()) {
                return std::unexpected(std::format(
                    "2a_f0 帧数 {} 与 2b-f0nsf 帧数 {} 不一致：{}", coarse->numel(),
                    fine->numel(), entry.wav));
            }
            pitch = coarse->to(torch::kInt64).contiguous();
            f0 = fine->to(torch::kFloat32).contiguous();
            pitchf = f0;
            if (pitch.numel() > 0) {
                const int64_t minimum = pitch.min().item<int64_t>();
                const int64_t maximum = pitch.max().item<int64_t>();
                if (minimum < 0 || maximum > 255) {
                    return std::unexpected(std::format(
                        "2a_f0 粗音高越界（min={} max={}，官方 coarse_f0 断言 1..255）：{}", minimum,
                        maximum, entry.wav));
                }
            }
        }
        const auto audio_cpu = audio->samples.to(torch::kCPU, torch::kFloat32).contiguous();
        auto spec = log_mel_spectrogram(audio_cpu, options.mel_params, /*center=*/false);
        int64_t t100 = spec.size(1);
        if (list.if_f0) {
            t100 = std::min(t100, f0.size(0));
        }
        t100 = std::min(t100, hubert->size(0) * 2);
        t100 = (t100 / 2) * 2;
        if (t100 <= 0) {
            return std::unexpected("官方样本对齐后帧数为 0：" + entry.wav);
        }
        Sample sample;
        sample.hubert = hubert->narrow(0, 0, t100 / 2).contiguous();
        sample.spec = spec.narrow(1, 0, t100).contiguous();
        if (list.if_f0) {
            sample.f0 = f0.narrow(0, 0, t100).contiguous();
            sample.pitch = pitch.narrow(0, 0, t100).contiguous();
            sample.pitchf = pitchf.narrow(0, 0, t100).contiguous();
        } else {
            sample.f0 = torch::empty({0}, torch::TensorOptions().dtype(torch::kFloat32));
            sample.pitch = torch::empty({0}, torch::TensorOptions().dtype(torch::kInt64));
            sample.pitchf = torch::empty({0}, torch::TensorOptions().dtype(torch::kFloat32));
        }
        sample.audio = audio_cpu;
        sample.has_audio = true;
        sample.rms =
            static_cast<float>(std::sqrt(audio_cpu.to(torch::kFloat64).pow(2).mean().item<double>()));
        sample.speaker_id = entry.speaker_id;
        return sample;
    } catch (const std::exception& error) {
        return std::unexpected(std::string{"load_official_sample 失败："} + error.what());
    }
}

// ============================================================================
// 官方 3_feature*.npy 目录 → 索引特征分组
// ============================================================================

std::expected<std::vector<IndexFeatureGroup>, std::string> load_official_feature_groups(
    const std::string& feature_dir, const std::string& multispeaker_manifest_path) {
    try {
        const auto directory = rvc::core::utf8_path(feature_dir);
        std::error_code error;
        if (!std::filesystem::is_directory(directory, error)) {
            return std::unexpected("特征目录不存在：" + feature_dir);
        }
        std::vector<std::filesystem::path> files;
        for (std::filesystem::directory_iterator iterator(
                 directory, std::filesystem::directory_options::skip_permission_denied, error);
             iterator != std::filesystem::directory_iterator(); iterator.increment(error)) {
            if (error) {
                return std::unexpected("遍历特征目录失败：" + error.message());
            }
            std::error_code entry_error;
            if (!iterator->is_regular_file(entry_error) || entry_error) {
                continue;
            }
            const auto name = iterator->path().filename().u8string();
            std::string text(reinterpret_cast<const char*>(name.data()), name.size());
            if (text.size() > 4 && (text.compare(text.size() - 4, 4, ".npy") == 0)) {
                files.push_back(iterator->path());
            }
        }
        std::sort(files.begin(), files.end(), [](const auto& left, const auto& right) {
            return to_utf8(left.filename()) < to_utf8(right.filename());
        });
        if (files.empty()) {
            return std::unexpected("特征目录里没有 *.npy：" + feature_dir);
        }
        const auto manifest_key_map =
            multispeaker_manifest_path.empty()
                ? std::map<std::string, int64_t>{}
                : read_manifest_key_to_speaker(multispeaker_manifest_path);
        const bool multispeaker_mode = !manifest_key_map.empty();
        std::map<int64_t, std::vector<Tensor>> features_by_speaker;
        std::vector<Tensor> single_group;
        int64_t dim = 0;
        for (const auto& file : files) {
            auto values = read_npy(to_utf8(file));
            if (!values) {
                return std::unexpected(values.error());
            }
            if (values->dim() != 2 || values->scalar_type() != torch::kFloat32) {
                return std::unexpected("3_feature*.npy 必须是 2D float32 [T, C]：" + to_utf8(file));
            }
            if (dim == 0) {
                dim = values->size(1);
                if (dim != 256 && dim != 768) {
                    return std::unexpected(
                        std::format("HuBERT 特征维度 {} 不是 256/768：{}", dim, to_utf8(file)));
                }
            } else if (values->size(1) != dim) {
                return std::unexpected(std::format("HuBERT 特征维度不一致（{} vs {}）：{}",
                                                   values->size(1), dim, to_utf8(file)));
            }
            std::optional<int64_t> speaker_id;
            if (multispeaker_mode) {
                const std::string stem = to_utf8(file.stem());
                auto found = manifest_key_map.find(stem);
                if (found != manifest_key_map.end()) {
                    speaker_id = found->second;
                } else {
                    const auto position = stem.rfind('_');
                    if (position != std::string::npos && position > 0) {
                        const auto prefix = stem.substr(0, position);
                        found = manifest_key_map.find(prefix);
                        if (found != manifest_key_map.end()) {
                            speaker_id = found->second;
                        }
                    }
                }
                if (!speaker_id) {
                    continue;  // 官方 train_index.py:110-119：清单模式只收能匹配的记录
                }
                features_by_speaker[*speaker_id].push_back(values->to(torch::kCPU).contiguous());
            } else {
                single_group.push_back(values->to(torch::kCPU).contiguous());
            }
        }
        std::vector<IndexFeatureGroup> groups;
        if (multispeaker_mode) {
            for (auto& [speaker_id, tensors] : features_by_speaker) {
                if (tensors.empty()) {
                    continue;
                }
                groups.push_back(
                    IndexFeatureGroup{speaker_id, torch::cat(tensors, 0).contiguous()});
            }
        } else {
            if (single_group.empty()) {
                return std::unexpected("特征目录没有可用 *.npy：" + feature_dir);
            }
            groups.push_back(
                IndexFeatureGroup{std::nullopt, torch::cat(single_group, 0).contiguous()});
        }
        if (groups.empty()) {
            return std::unexpected("特征目录里没有能匹配说话人清单的特征：" + feature_dir);
        }
        return groups;
    } catch (const std::exception& error) {
        return std::unexpected(std::string{"读取官方特征目录失败："} + error.what());
    }
}

}  // namespace rvc::train
