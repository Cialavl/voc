#include <boost/json.hpp>

#include <cmath>
#include <cstdio>
import std;
import tvlib.profile;
import voc.audio.buffer.audio_clip;
import voc.audio.codec;
import voc.workflows.workshop.project.slice_project;
import voc.workflows.workshop.voice_export;
import voc.workshop.emotion;

import voc.foundation.paths;
import voc.foundation.text;

namespace voc {
namespace {

namespace json = boost::json;

bool read_samples(const std::string& text, double& start, double& end) {
    const std::string tag = "samples@24000=";
    const auto pos = text.find(tag);
    if (pos == std::string::npos) return false;
    std::int64_t first{}, last{};
    char comma{};
    std::istringstream input(text.substr(pos + tag.size()));
    if (!(input >> first >> comma >> last) || comma != ',' || first < 0 || last <= first) return false;
    start = SliceProject::seconds(first);
    end = SliceProject::seconds(last);
    return true;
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
    if (cut.source_block > 0) out["source_block"] = cut.source_block;
    out["start_sample"] = SliceProject::sample(cut.start);
    out["end_sample"] = SliceProject::sample(cut.end);
    out["approximate"] = cut.approximate;
    out["confirmed"] = cut.confirmed;
    out["review_reason"] = cut.review_reason;
    out["start"] = cut.start;
    out["end"] = cut.end;
    out["text"] = cut.text;
    if (!cut.recognized_text.empty()) out["recognized_text"] = cut.recognized_text;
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
        const bool exact = read_samples(from, start, end);
        if (!exact && (!parse_range(from, start, end) || !std::isfinite(start) || !std::isfinite(end) || end <= start)) continue;
        SliceCut cut;
        cut.approximate = !exact || from.contains("approximate=1");
        cut.start = start;
        cut.end = end;
        cut.text = trim_text(read_text_file(text_path));
        cut.language = language;
        cut.confidence = parse_confidence(from);
        constexpr std::string_view marker = "\nsource_block=";
        if (auto pos = from.find(marker); pos != std::string::npos) {
            int block = 0;
            const auto parsed = std::from_chars(from.data() + pos + marker.size(), from.data() + from.size(), block);
            if (parsed.ec == std::errc{} && block > 0) cut.source_block = block;
        }
        imported.push_back(std::move(cut));
    }
    if (imported.empty()) {
        error = "该角色目录下没有可导入的切片（需要 source.txt + from.txt）";
        return false;
    }
    cuts = std::move(imported);
    excluded.clear();
    character = char_name;
    recheck();
    return true;
}

bool SliceProject::save_json(const std::string& path, std::string& error) const {
    json::object root;
    root["version"] = kVersion;
    root["edit_rate"] = kEditRate;
    root["name"] = name;
    root["character"] = character;
    root["raw_dir"] = raw_dir;
    root["language"] = language;
    root["notes"] = notes;
    root["excluded"] = json::value_from(excluded);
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
    file.close();
    if (!file) { error = "切点文件写入失败：" + path; return false; }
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
    if (json_number(root, "edit_rate", kEditRate) != kEditRate) {
        error = "切点文件编辑采样率不是 24 kHz";
        return false;
    }
    name = json_string(root, "name");
    character = json_string(root, "character");
    raw_dir = json_string(root, "raw_dir");
    language = json_string(root, "language", "zh");
    notes = json_string(root, "notes");
    excluded.clear();
    if (const auto* lines = root.as_object().if_contains("excluded"); lines && lines->is_array())
        for (const auto& line : lines->as_array())
            if (line.is_string()) excluded.emplace_back(line.as_string());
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
            const auto& obj = item.as_object();
            const auto flag = [&](const char* key) {
                const auto* value = obj.if_contains(key);
                return value && value->is_bool() && value->as_bool();
            };
            if (obj.contains("start_sample") || obj.contains("end_sample")) {
                const auto* first = obj.if_contains("start_sample");
                const auto* last = obj.if_contains("end_sample");
                if (!first || !last || !first->is_int64() || !last->is_int64()) {
                    error = "切点采样范围不完整或格式错误";
                    return false;
                }
                cut.start = seconds(first->as_int64());
                cut.end = seconds(last->as_int64());
                cut.approximate = flag("approximate");
            } else {
                cut.start = json_number(item, "start");
                cut.end = json_number(item, "end");
                cut.approximate = true;
            }
            cut.confirmed = flag("confirmed");
            if (const auto* block = obj.if_contains("source_block"); block && block->is_int64() &&
                block->as_int64() > 0 && block->as_int64() <= std::numeric_limits<int>::max())
                cut.source_block = static_cast<int>(block->as_int64());
            cut.review_reason = json_string(item, "review_reason");
            cut.text = json_string(item, "text");
            cut.recognized_text = json_string(item, "recognized_text");
            cut.language = json_string(item, "language", language);
            cut.confidence = json_number(item, "confidence", -1.0);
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

bool SliceProject::apply(const SliceEdit& edit, int& selection, std::string& error) {
    const auto fail = [&](const char* why) { error = why; return false; };
    const int i = edit.row;
    const int n = static_cast<int>(cuts.size());
    if (i < 0 || i >= n) return fail("请先选中区间");
    auto& cut = cuts[i];
    const auto a = sample(cut.start), b = sample(cut.end);
    int next = i;
    if (edit.action == SliceAction::Remove) {
        cuts.erase(cuts.begin() + i);
        next = std::min(i, n - 2);
    } else if (edit.action == SliceAction::MergePrevious) {
        if (i == 0) return fail("第一段没有上一段");
        auto& prev = cuts[i - 1];
        if (prev.end > cut.start || cut.end <= cut.start) return fail("请先修正重叠或倒置的区间");
        for (int j = 0; j < i - 1; ++j)
            if (cuts[j].end > prev.start) return fail("合并范围与其他区间重叠");
        if (i + 1 < n && cuts[i + 1].start < cut.end) return fail("合并范围与下一段重叠");
        prev.end = cut.end;
        if (!prev.text.empty() && !cut.text.empty()) prev.text += " ";
        prev.text += cut.text;
        prev.recognized_text.clear();
        if (prev.source_block != cut.source_block) prev.source_block = 0;
        prev.confidence = std::min(prev.confidence, cut.confidence);
        prev.approximate |= cut.approximate;
        prev.confirmed = false;
        cuts.erase(cuts.begin() + i);
        next = i - 1;
    } else if (edit.action == SliceAction::Split) {
        if (edit.first - a < kEditRate / 20 || b - edit.first < kEditRate / 20)
            return fail("播放头两侧各需至少 50 ms");
        if (trim_text(edit.text).empty() || trim_text(edit.right_text).empty())
            return fail("请分别填写并确认左右两段台词");
        if (i + 1 < n && sample(cuts[i + 1].start) < edit.first) return fail("请先修正与下一段的重叠");
        auto right = cut;
        cut.end = right.start = seconds(edit.first);
        cut.text = trim_text(edit.text);
        right.text = trim_text(edit.right_text);
        cut.recognized_text.clear();
        right.recognized_text.clear();
        cut.confirmed = right.confirmed = true;
        cuts.insert(cuts.begin() + i + 1, std::move(right));
        next = i + 1;
    } else {
        const auto first = edit.first, last = edit.last;
        if (!valid() || first < 0 || last > static_cast<std::int64_t>(samples().size()) || first >= last)
            return fail("起点须早于终点，且都在音频内");
        const bool left = edit.link_shared && i > 0 && sample(cuts[i - 1].end) == a && first != a;
        const bool right = edit.link_shared && i + 1 < n && sample(cuts[i + 1].start) == b && last != b;
        if ((left && first <= sample(cuts[i - 1].start)) || (right && last >= sample(cuts[i + 1].end)))
            return fail("联动后相邻区间将为空或倒置");
        // 旧工程可能已经重叠。允许缩小原重叠，禁止扩大、越过邻段或引入新重叠。
        for (int j = 0; j < i; ++j) {
            if (left && j == i - 1) continue;
            const auto end = sample(cuts[j].end);
            if (first < std::min(a, end) || (left && first > a && end > a) || first < sample(cuts[j].start))
                return fail("起点与前面的区间冲突");
        }
        for (int j = i + 1; j < n; ++j) {
            if (right && j == i + 1) continue;
            const auto start = sample(cuts[j].start);
            if (last > std::max(b, start) || (right && last < b && start < b) || first > start)
                return fail("终点与后面的区间冲突");
        }
        if (left) { cuts[i - 1].end = seconds(first); cuts[i - 1].confirmed = false; }
        if (right) { cuts[i + 1].start = seconds(last); cuts[i + 1].confirmed = false; }
        cut.start = seconds(first);
        cut.end = seconds(last);
        cut.text = trim_text(edit.text);
        cut.confirmed = true;
    }
    selection = next;
    update_checks(i - 1, i + 1);
    return true;
}

int SliceProject::first_visible(double time) const {
    return static_cast<int>(std::upper_bound(max_ends.begin(), max_ends.end(), time) - max_ends.begin());
}

void SliceProject::recheck() {
    for (auto& cut : cuts) {
        cut.start = seconds(sample(cut.start));
        cut.end = seconds(sample(cut.end));
    }
    std::stable_sort(cuts.begin(), cuts.end(), [](const SliceCut& a, const SliceCut& b) { return a.start < b.start; });
    update_checks(0, static_cast<int>(cuts.size()));
}

void SliceProject::update_checks(int first, int last) {
    review_rows.clear();
    max_ends.clear();
    const auto data = samples();
    const double total = duration();
    const auto energy = [&](double time) {
        constexpr std::size_t radius = kEditRate / 40;
        const auto center = static_cast<std::size_t>(sample(std::clamp(time, 0.0, total)));
        const auto begin = center > radius ? center - radius : 0;
        const auto end = std::min(data.size(), center + radius);
        double sum = 0.0;
        for (auto k = begin; k < end; ++k) sum += static_cast<double>(data[k]) * data[k];
        return end > begin ? std::sqrt(sum / (end - begin)) : 0.0;
    };
    int farthest = -1;
    for (int i = 0; i < static_cast<int>(cuts.size()); ++i) {
        auto& cut = cuts[i];
        cut.id = i + 1;
        if (i >= first && i <= last) {
            cut.issues.clear();
            if (cut.start < 0 || cut.end <= cut.start || (valid() && cut.end > total))
                add_issue(cut, "invalid_range", "区间越界或起止时间无效", 2);
            if (trim_text(cut.text).empty()) add_issue(cut, "empty_text", "没有对应文字", 2);
            if (cut.duration() < 0.8) add_issue(cut, "too_short", "切片过短（<0.8s）", 1);
            if (cut.duration() > 15.0) add_issue(cut, "too_long", "切片过长（>15s）", 1);
            if (!cut.review_reason.empty()) add_issue(cut, "review", cut.review_reason.c_str(), 1);
            if (cut.approximate) add_issue(cut, "approximate", "旧记录，原始采样位置未知", 1);
            if (cut.confidence < 0) add_issue(cut, "unscored", "置信度未评估", 1);
            else if (cut.confidence < 0.30) add_issue(cut, "low_confidence", "对齐置信度很低", 2);
            else if (cut.confidence < 0.60) add_issue(cut, "low_confidence", "对齐置信度偏低", 1);
            if (valid() && pcm->speech_rms > 0.0 && std::max(energy(cut.start), energy(cut.end)) > pcm->speech_rms * 1.8)
                add_issue(cut, "boundary_voice", "边界可能切断人声", 1);
        } else {
            std::erase_if(cut.issues, [](const auto& issue) { return issue.code == "overlap"; });
        }
        // 起点已排序。只需维护最远终点，其余仍活动的区间在进入时已被标记。
        if (cut.end > cut.start && farthest >= 0 && cuts[farthest].end > cut.start) {
            add_issue(cut, "overlap", "与其他区间重叠", 2);
            add_issue(cuts[farthest], "overlap", "与其他区间重叠", 2);
        }
        if (farthest < 0 || cut.end > cuts[farthest].end) farthest = i;
        max_ends.push_back(cuts[farthest].end);
    }
    for (int i = 0; i < static_cast<int>(cuts.size()); ++i) {
        const auto& cut = cuts[i];
        if (!cut.issues.empty() && (!cut.confirmed ||
            std::ranges::any_of(cut.issues, [](const auto& issue) { return issue.severity >= 2; })))
            review_rows.push_back(i);
    }
}

bool SliceProject::validate_export(std::string& error) const {
    if (!valid() || cuts.empty()) { error = "没有可导出的音频区间"; return false; }
    SliceProject checked = *this;
    checked.recheck();
    for (const auto& cut : checked.cuts) {
        for (const auto& issue : cut.issues) {
            if (issue.code == "invalid_range" || issue.code == "overlap" || issue.code == "empty_text") {
                error = std::format("第 {} 段：{}", cut.id, issue.message);
                return false;
            }
        }
    }
    return true;
}

bool SliceProject::export_longcat(const std::string& root, const std::string& char_name, std::string& error) const {
    if (!validate_export(error)) return false;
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
        const std::size_t begin = static_cast<std::size_t>(sample(cut.start));
        const std::size_t end = static_cast<std::size_t>(sample(cut.end));
        if (end <= begin) continue;
        std::vector<float> mono(samples.begin() + static_cast<std::ptrdiff_t>(begin), samples.begin() + static_cast<std::ptrdiff_t>(end));
        vocsp::write_wav(path_join(dir, "source.wav"), mono, kEditRate);
        std::ofstream text_file(to_path(path_join(dir, "source.txt")), std::ios::binary);
        text_file << cut.text;
        std::ofstream from_file(to_path(path_join(dir, "from.txt")), std::ios::binary);
        from_file << "源: raw/" << safe_char << "/" << source_name << "\n"
                  << "时间: [" << std::fixed << std::setprecision(6) << cut.start << "s-" << cut.end << "s]\nsamples@24000=" << begin << "," << end
                  << (cut.approximate ? "\napproximate=1\n" : "\n")
                  << "情绪: 切片\n场景: 工作台\n对齐置信度: " << std::setprecision(2) << cut.confidence << "\n";
        if (cut.source_block > 0) from_file << "source_block=" << cut.source_block << "\n";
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
    if (!validate_export(error)) return false;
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
        const std::size_t begin = static_cast<std::size_t>(sample(cut.start));
        const std::size_t end = static_cast<std::size_t>(sample(cut.end));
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
    written = 0;
    if (!validate_export(error)) return false;
    const auto samples = this->samples();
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
            const std::size_t begin = static_cast<std::size_t>(sample(cut.start));
            const std::size_t end = static_cast<std::size_t>(sample(cut.end));
            if (end <= begin) continue;
            std::vector<float> chunk(samples.begin() + static_cast<std::ptrdiff_t>(begin),
                samples.begin() + static_cast<std::ptrdiff_t>(end));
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
                const auto info = tvlib::profile::write_profile(chunk, kHop, kOffset, path_join(voice_dir, "profile.pt"));
                vocsp::write_wav(path_join(voice_dir, "source.wav"), chunk, kEditRate);
                write_text_file(path_join(voice_dir, "source.txt"), cut.text + "\n");
                const std::string source_name = audio.source_path.empty() ? std::string("audio") : path_filename(audio.source_path);
                std::ostringstream from;
                from << "源: raw/" << safe_char << "/" << source_name << "\n"
                     << "时间: [" << std::fixed << std::setprecision(6) << cut.start << "s-" << cut.end << "s]\nsamples@24000=" << begin << "," << end
                  << (cut.approximate ? "\napproximate=1\n" : "\n")
                     << "情绪: " << tag.emotion << "\n场景: " << tag.scene
                     << "\n对齐置信度: " << std::setprecision(2) << cut.confidence << "\n";
                if (cut.source_block > 0) from << "source_block=" << cut.source_block << "\n";
                from << "valid_samples=" << chunk.size() << "\npadding_samples=" << info.padding_samples << "\n";
                write_text_file(path_join(voice_dir, "from.txt"), from.str());
                std::string verify_error;
                if (!tvlib::profile::verify_profile(path_join(voice_dir, "profile.pt"), info.frames, verify_error)) {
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
