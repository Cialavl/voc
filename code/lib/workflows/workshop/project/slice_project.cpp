#include "lib/workflows/workshop/project/slice_project.h"

#include "lib/audio/buffer/audio_clip.h"
#include "lib/foundation/paths/fsutil.h"
#include "lib/foundation/text/text.h"
#include "lib/audio/codec/audio_source.h"
#include "lib/workflows/workshop/voice_export/emotion.h"
#include "lib/workflows/workshop/voice_export/profile.h"
#include "lib/workflows/workshop/voice_export/quality.h"
#include "lib/audio/codec/wav_io.h"

#include <boost/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <numeric>
#include <string_view>

namespace voc {
namespace {

namespace json = boost::json;

double parse_time(const std::string& line, const char* tag) {
    const auto pos = line.find(tag);
    if (pos == std::string::npos) return -1.0;
    const auto end = line.find(']', pos);
    if (end == std::string::npos) return -1.0;
    const std::string inside = line.substr(pos + std::string(tag).size(), end - pos - std::string(tag).size());
    const auto dash = inside.find('-');
    if (dash == std::string::npos) return -1.0;
    const auto from = inside.substr(0, dash);
    const auto to = inside.substr(dash + 1);
    char* end_ptr = nullptr;
    const double start = std::strtod(from.c_str(), &end_ptr);
    if (end_ptr == from.c_str()) return -1.0;
    (void)to;
    return start;
}

double parse_confidence(const std::string& text) {
    const auto pos = text.find("对齐置信度:");
    if (pos == std::string::npos) return -1.0;
    const char* begin = text.c_str() + pos + std::string("对齐置信度:").size();
    while (*begin == ' ' || *begin == '\t') ++begin;
    char* end = nullptr;
    const double value = std::strtod(begin, &end);
    return end == begin ? -1.0 : value;
}

bool ensure_tree(const std::string& path) {
    if (path.empty()) return false;
    if (is_directory(path)) return true;
    std::error_code ec;
    std::filesystem::create_directories(to_path(path), ec);
    return !ec && is_directory(path);
}

bool parse_range(const std::string& text, double& start, double& end) {
    const auto pos = text.find("[");
    const auto dash = text.find('-', pos == std::string::npos ? 0 : pos);
    const auto close = text.find(']', dash == std::string::npos ? 0 : dash);
    if (pos == std::string::npos || dash == std::string::npos || close == std::string::npos) return false;
    const auto a = text.substr(pos + 1, dash - pos - 1);
    const auto b = text.substr(dash + 1, close - dash - 1);
    char* e1 = nullptr;
    char* e2 = nullptr;
    start = std::strtod(a.c_str(), &e1);
    end = std::strtod(b.c_str(), &e2);
    return e1 != a.c_str() && e2 != b.c_str();
}

std::string trim_text(std::string value) {
    while (!value.empty() && (value.back() == '\n' || value.back() == '\r' || value.back() == ' ' || value.back() == '\t'))
        value.pop_back();
    std::size_t begin = 0;
    while (begin < value.size() && (value[begin] == ' ' || value[begin] == '\t' || value[begin] == '\n' || value[begin] == '\r'))
        ++begin;
    return value.substr(begin);
}

std::string sanitize_name(std::string name) {
    for (char& ch : name)
        if (ch == '\\' || ch == '/' || ch == ':' || ch == '*' || ch == '?' || ch == '"' || ch == '<' || ch == '>' || ch == '|')
            ch = '_';
    return name;
}

void add_issue(SliceCut& cut, const char* code, const char* message, int severity) {
    for (const SliceIssue& issue : cut.issues)
        if (issue.code == code) return;
    cut.issues.push_back(SliceIssue{code, message, severity});
}

json::object issue_to_json(const SliceIssue& issue) {
    json::object out;
    out["code"] = issue.code;
    out["message"] = issue.message;
    out["severity"] = issue.severity;
    return out;
}

json::object cut_to_json(const SliceCut& cut) {
    json::object out;
    out["id"] = cut.id;
    out["start"] = cut.start;
    out["end"] = cut.end;
    out["text"] = cut.text;
    out["language"] = cut.language;
    out["confidence"] = cut.confidence;
    json::array issues;
    for (const SliceIssue& issue : cut.issues) issues.push_back(issue_to_json(issue));
    out["issues"] = std::move(issues);
    return out;
}

std::string json_string(const json::value& value, std::string_view key, const std::string& fallback = {}) {
    if (!value.is_object()) return fallback;
    const auto& obj = value.as_object();
    const auto it = obj.find(key);
    if (it == obj.end() || !it->value().is_string()) return fallback;
    return std::string(it->value().as_string());
}

double json_number(const json::value& value, std::string_view key, double fallback = 0.0) {
    if (!value.is_object()) return fallback;
    const auto& obj = value.as_object();
    const auto it = obj.find(key);
    if (it == obj.end() || !it->value().is_number()) return fallback;
    return it->value().to_number<double>();
}

} // namespace

bool SliceProject::load_audio(const std::string& media_path, const std::string& char_name, const std::string& raw_root,
    std::string& error) {
    vocsp::AudioBuffer buffer = vocsp::decode_audio(media_path, kEditRate);
    if (buffer.empty()) {
        error = "无法解码音频：" + media_path;
        return false;
    }
    pcm = SliceSamples::analyze(std::move(buffer.mono));
    character = char_name;
    this->raw_dir = raw_root;
    audio.source_path = media_path;
    audio.source_seconds = duration();
    WavInfo info;
    if (wav_info(media_path, info)) {
        audio.source_sample_rate = info.sample_rate;
        audio.source_channels = info.channels;
        audio.source_bits = info.bits;
        audio.source_seconds = info.seconds;
    } else {
        audio.source_sample_rate = kEditRate;
        audio.source_channels = 1;
        audio.source_bits = 16;
    }
    return true;
}

bool SliceProject::import_slice_output(const std::string& output_root, const std::string& char_name,
    std::string& error, std::filesystem::file_time_type min_mtime) {
    const std::string role_dir = path_join(output_root, char_name);
    if (!is_directory(role_dir)) {
        error = "找不到切片输出角色目录：" + role_dir;
        return false;
    }
    std::vector<SliceCut> imported;
    for (const auto& entry : list_directory(role_dir)) {
        if (!entry.directory) continue;
        const std::string text_path = path_join(entry.path, "source.txt");
        const std::string from_path = path_join(entry.path, "from.txt");
        if (!path_exists(text_path) || !path_exists(from_path)) continue;
        // 目录 mtime 在“复用旧目录、只覆盖文件”时不会更新；用切片文件本身的 mtime 判断本次分析产物。
        std::error_code mtime_error;
        auto mtime = std::filesystem::last_write_time(to_path(from_path), mtime_error);
        if (!mtime_error) {
            const auto text_mtime = std::filesystem::last_write_time(to_path(text_path), mtime_error);
            if (!mtime_error && text_mtime > mtime) mtime = text_mtime;
            const std::string wav_path = path_join(entry.path, "source.wav");
            if (path_exists(wav_path)) {
                const auto wav_mtime = std::filesystem::last_write_time(to_path(wav_path), mtime_error);
                if (!mtime_error && wav_mtime > mtime) mtime = wav_mtime;
            }
        }
        if (mtime_error || mtime < min_mtime) continue;
        const std::string from = read_text_file(from_path);
        double start = 0.0, end = 0.0;
        if (!parse_range(from, start, end) || end <= start) continue;
        SliceCut cut;
        cut.start = start;
        cut.end = end;
        cut.text = trim_text(read_text_file(text_path));
        cut.language = language;
        cut.confidence = parse_confidence(from);
        if (cut.confidence < 0.0) cut.confidence = 1.0;
        imported.push_back(std::move(cut));
    }
    if (imported.empty()) {
        error = "该角色目录下没有可导入的切片（需要 source.txt + from.txt）";
        return false;
    }
    std::sort(imported.begin(), imported.end(), [](const SliceCut& a, const SliceCut& b) { return a.start < b.start; });
    for (std::size_t i = 0; i < imported.size(); ++i) imported[i].id = static_cast<int>(i) + 1;
    cuts = std::move(imported);
    character = char_name;
    recheck();
    return true;
}

bool SliceProject::save_json(const std::string& path, std::string& error) const {
    json::object root;
    root["version"] = kVersion;
    root["name"] = name;
    root["character"] = character;
    root["raw_dir"] = raw_dir;
    root["language"] = language;
    root["notes"] = notes;
    json::object audio_obj;
    audio_obj["source_path"] = audio.source_path;
    audio_obj["source_sample_rate"] = audio.source_sample_rate;
    audio_obj["source_channels"] = audio.source_channels;
    audio_obj["source_bits"] = audio.source_bits;
    audio_obj["source_seconds"] = audio.source_seconds;
    root["audio"] = std::move(audio_obj);
    json::array cut_array;
    for (const SliceCut& cut : cuts) cut_array.push_back(cut_to_json(cut));
    root["cuts"] = std::move(cut_array);
    std::ofstream file(to_path(path), std::ios::binary);
    if (!file) {
        error = "无法写入切点文件：" + path;
        return false;
    }
    file << json::serialize(root);
    return true;
}

bool SliceProject::load_json(const std::string& path, std::string& error) {
    std::ifstream file(to_path(path), std::ios::binary);
    if (!file) {
        error = "无法读取切点文件：" + path;
        return false;
    }
    std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    boost::system::error_code ec;
    json::value root = json::parse(text, ec);
    if (ec || !root.is_object()) {
        error = "切点文件 JSON 解析失败";
        return false;
    }
    name = json_string(root, "name");
    character = json_string(root, "character");
    raw_dir = json_string(root, "raw_dir");
    language = json_string(root, "language", "zh");
    notes = json_string(root, "notes");
    if (root.as_object().contains("audio") && root.as_object().at("audio").is_object()) {
        const json::value& a = root.as_object().at("audio");
        audio.source_path = json_string(a, "source_path");
        audio.source_sample_rate = static_cast<int>(json_number(a, "source_sample_rate"));
        audio.source_channels = static_cast<int>(json_number(a, "source_channels"));
        audio.source_bits = static_cast<int>(json_number(a, "source_bits"));
        audio.source_seconds = json_number(a, "source_seconds");
    }
    cuts.clear();
    if (root.as_object().contains("cuts") && root.as_object().at("cuts").is_array()) {
        for (const json::value& item : root.as_object().at("cuts").as_array()) {
            if (!item.is_object()) continue;
            SliceCut cut;
            cut.id = static_cast<int>(json_number(item, "id", static_cast<double>(cuts.size() + 1)));
            cut.start = json_number(item, "start");
            cut.end = json_number(item, "end");
            cut.text = json_string(item, "text");
            cut.language = json_string(item, "language", language);
            cut.confidence = json_number(item, "confidence", 1.0);
            cuts.push_back(std::move(cut));
        }
    }
    if (audio.source_path.empty() && cuts.empty()) {
        error = "切点文件里没有音频路径或切点";
        return false;
    }
    recheck();
    return true;
}

std::shared_ptr<const SliceSamples> SliceSamples::analyze(std::vector<float> samples) {
    auto result = std::make_shared<SliceSamples>();
    if (!samples.empty()) {
        const int win = SliceProject::kEditRate / 50;   // 20 ms
        std::vector<float> frames;
        frames.reserve(samples.size() / static_cast<std::size_t>(win));
        for (std::size_t i = 0; i + static_cast<std::size_t>(win) <= samples.size(); i += static_cast<std::size_t>(win)) {
            double sum = 0.0;
            for (int j = 0; j < win; ++j) sum += static_cast<double>(samples[i + static_cast<std::size_t>(j)]) * samples[i + static_cast<std::size_t>(j)];
            frames.push_back(static_cast<float>(std::sqrt(sum / win)));
        }
        if (!frames.empty()) {
            const auto rank = frames.begin() + frames.size() * 3 / 4;
            std::nth_element(frames.begin(), rank, frames.end());
            result->speech_rms = *rank;
        }
    }
    result->mono = std::move(samples);
    return result;
}

void SliceProject::recheck() {
    std::sort(cuts.begin(), cuts.end(), [](const SliceCut& a, const SliceCut& b) { return a.start < b.start; });
    const double total = duration();
    const auto samples = this->samples();
    const double speech_rms = pcm ? pcm->speech_rms : 0.0;
    for (std::size_t i = 0; i < cuts.size(); ++i) {
        SliceCut& cut = cuts[i];
        cut.id = static_cast<int>(i) + 1;
        cut.issues.clear();
        for (const SliceIssue& issue : check_cut(cut, cuts)) cut.issues.push_back(issue);
        if (cut.start < 0.0) add_issue(cut, "negative_start", "起点小于 0", 2);
        if (total > 0.0 && cut.end > total + 0.05) add_issue(cut, "past_end", "终点超过音频长度", 2);
        if (!samples.empty() && speech_rms > 0.0) {
            const int radius = kEditRate / 40;  // 25 ms
            const auto energy_at = [&](double time) {
                const std::size_t center = static_cast<std::size_t>(std::clamp(time, 0.0, total) * kEditRate);
                const std::size_t begin = center > static_cast<std::size_t>(radius) ? center - static_cast<std::size_t>(radius) : 0;
                const std::size_t end = std::min(samples.size(), center + static_cast<std::size_t>(radius));
                if (end <= begin) return 0.0f;
                double sum = 0.0;
                for (std::size_t k = begin; k < end; ++k) sum += static_cast<double>(samples[k]) * samples[k];
                return static_cast<float>(std::sqrt(sum / (end - begin)));
            };
            const float edge = std::max(energy_at(cut.start), energy_at(cut.end));
            if (edge > speech_rms * 1.8f) add_issue(cut, "boundary_voice", "切点落在语音上（可能切断字）", 1);
        }
    }
}

std::vector<SliceIssue> SliceProject::check_cut(const SliceCut& cut, const std::vector<SliceCut>& all) {
    std::vector<SliceIssue> issues;
    const double d = cut.duration();
    if (d < 0.8) issues.push_back({"too_short", "切片过短（<0.8s）", 1});
    if (d > 15.0) issues.push_back({"too_long", "切片过长（>15s）", 1});
    if (trim_text(cut.text).empty()) issues.push_back({"empty_text", "没有对应文字", 2});
    if (cut.confidence < 0.30) issues.push_back({"low_confidence", "对齐置信度很低", 2});
    else if (cut.confidence < 0.60) issues.push_back({"low_confidence", "对齐置信度偏低", 1});
    for (const SliceCut& other : all) {
        if (other.id == cut.id) continue;
        if (cut.start < other.end - 0.001 && cut.end > other.start + 0.001 && cut.start < other.start)
            issues.push_back({"overlap", "与相邻切片重叠", 2});
    }
    return issues;
}

bool SliceProject::export_longcat(const std::string& root, const std::string& char_name, std::string& error) const {
    const auto samples = this->samples();
    const std::string safe_char = sanitize_name(char_name.empty() ? character : char_name);
    const std::string base = path_join(root, safe_char);
    if (!ensure_tree(root)) {
        error = "无法创建龙猫导出根目录：" + root;
        return false;
    }
    if (!ensure_tree(base)) {
        error = "无法创建角色目录：" + base;
        return false;
    }
    const std::string source_name = audio.source_path.empty() ? std::string("audio") : path_filename(audio.source_path);
    try {
    for (const SliceCut& cut : cuts) {
        if (cut.end <= cut.start) continue;
        const std::string name = sanitize_name(std::to_string(cut.id) + "_" + std::to_string(static_cast<int>(cut.start * 1000)) + "ms");
        const std::string dir = path_join(base, name);
        ensure_directory(dir);
        const std::size_t begin = static_cast<std::size_t>(std::clamp(cut.start, 0.0, duration()) * kEditRate);
        const std::size_t end = static_cast<std::size_t>(std::clamp(cut.end, 0.0, duration()) * kEditRate);
        if (end <= begin) continue;
        std::vector<float> mono(samples.begin() + static_cast<std::ptrdiff_t>(begin), samples.begin() + static_cast<std::ptrdiff_t>(end));
        vocsp::write_wav(path_join(dir, "source.wav"), mono, kEditRate);
        std::ofstream text_file(to_path(path_join(dir, "source.txt")), std::ios::binary);
        text_file << cut.text;
        std::ofstream from_file(to_path(path_join(dir, "from.txt")), std::ios::binary);
        from_file << "源: raw/" << safe_char << "/" << source_name << "\n"
                  << "时间: [" << std::fixed << std::setprecision(1) << cut.start << "s-" << cut.end << "s]\n"
                  << "情绪: 切片\n场景: 工作台\n对齐置信度: " << std::setprecision(2) << cut.confidence << "\n";
    }
        std::string json_error;
        save_json(path_join(base, "cuts.json"), json_error);
    } catch (const std::exception& e) {
        error = std::string("导出龙猫切片失败：") + e.what();
        return false;
    }
    return true;
}

bool SliceProject::export_gsv(const std::string& root, const std::string& speaker, const std::string& lang,
    std::string& error) const {
    const auto samples = this->samples();
    if (!ensure_tree(root)) {
        error = "无法创建 GSV 导出目录：" + root;
        return false;
    }
    std::ofstream list_file(to_path(path_join(root, "slices.list")), std::ios::binary);
    if (!list_file) {
        error = "无法写入 GSV 清单";
        return false;
    }
    try {
    for (const SliceCut& cut : cuts) {
        if (cut.end <= cut.start) continue;
        const std::size_t begin = static_cast<std::size_t>(std::clamp(cut.start, 0.0, duration()) * kEditRate);
        const std::size_t end = static_cast<std::size_t>(std::clamp(cut.end, 0.0, duration()) * kEditRate);
        if (end <= begin) continue;
        vocsp::AudioBuffer buffer;
        buffer.sample_rate = kEditRate;
        buffer.mono.assign(samples.begin() + static_cast<std::ptrdiff_t>(begin), samples.begin() + static_cast<std::ptrdiff_t>(end));
        vocsp::resample_sinc(buffer, 32000);
        const std::string name = sanitize_name(speaker) + "_" + std::to_string(cut.id) + ".wav";
        const std::string wav_path = path_join(root, name);
        vocsp::write_wav(wav_path, buffer.mono, buffer.sample_rate);
        list_file << wav_path << "|" << speaker << "|" << (lang.empty() ? language : lang) << "|" << cut.text << "\n";
    }
        std::string json_error;
        save_json(path_join(root, "cuts.json"), json_error);
    } catch (const std::exception& e) {
        error = std::string("导出 GSV 失败：") + e.what();
        return false;
    }
    return true;
}

bool SliceProject::export_voice_pack(const std::string& voices_root, const std::string& char_name,
    int& written, std::string& error) const {
    const auto samples = this->samples();
    written = 0;
    const std::string safe_char = sanitize_name(char_name.empty() ? character : char_name);
    if (!ensure_tree(voices_root)) {
        error = "无法创建音色库目录：" + voices_root;
        return false;
    }
    constexpr int kHop = 2048;
    constexpr int kOffset = 3;
    std::map<std::string, int> counters;
    int failed = 0;
    try {
        for (const SliceCut& cut : cuts) {
            if (cut.end <= cut.start) continue;
            const std::size_t begin = static_cast<std::size_t>(std::clamp(cut.start, 0.0, duration()) * kEditRate);
            const std::size_t end = static_cast<std::size_t>(std::clamp(cut.end, 0.0, duration()) * kEditRate);
            if (end <= begin) continue;
            std::vector<float> chunk(samples.begin() + static_cast<std::ptrdiff_t>(begin),
                samples.begin() + static_cast<std::ptrdiff_t>(end));
            const std::size_t usable = chunk.size() / kHop * kHop;
            if (usable < static_cast<std::size_t>(kHop)) {
                ++failed;
                continue;
            }
            chunk.resize(usable);
            vocsp::normalize_audio(chunk, kEditRate, vocsp::NormalizeOptions{});

            const auto tag = vocsp::classify_emotion(cut.text);
            const std::string base = safe_char + "_" + tag.emotion + "_" + tag.scene;
            int& counter = counters[base];
            std::string name;
            std::string voice_dir;
            do {
                ++counter;
                name = counter == 1 ? base : base + "_" + std::to_string(counter);
                voice_dir = path_join(voices_root, name);
            } while (is_directory(voice_dir));
            if (!ensure_tree(voice_dir)) {
                ++failed;
                continue;
            }
            try {
                const auto info = vocsp::write_profile(chunk, kHop, kOffset, path_join(voice_dir, "profile.pt"));
                vocsp::write_wav(path_join(voice_dir, "source.wav"), chunk, kEditRate);
                write_text_file(path_join(voice_dir, "source.txt"), cut.text + "\n");
                const std::string source_name = audio.source_path.empty() ? std::string("audio") : path_filename(audio.source_path);
                std::ostringstream from;
                from << "源: raw/" << safe_char << "/" << source_name << "\n"
                     << "时间: [" << std::fixed << std::setprecision(1) << cut.start << "s-" << cut.end << "s]\n"
                     << "情绪: " << tag.emotion << "\n场景: " << tag.scene
                     << "\n对齐置信度: " << std::setprecision(2) << cut.confidence << "\n";
                write_text_file(path_join(voice_dir, "from.txt"), from.str());
                std::string verify_error;
                if (!vocsp::verify_profile(path_join(voice_dir, "profile.pt"), info.frames, verify_error)) {
                    ++failed;
                    continue;
                }
                ++written;
            } catch (const std::exception& e) {
                ++failed;
                if (error.empty()) error = name + "：" + e.what();
            }
        }
    } catch (const std::exception& e) {
        error = std::string("生成音色包失败：") + e.what();
        return false;
    }
    if (failed > 0) error = "有 " + std::to_string(failed) + " 个切片生成失败" + (error.empty() ? "" : "：" + error);
    return written > 0;
}

} // namespace voc
