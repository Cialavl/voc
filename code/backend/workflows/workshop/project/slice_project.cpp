#include <cmath>
#include <cstdio>
import std;
import voc.longcat.profile;
import voc.audio.buffer.audio_clip;
import voc.audio.codec;
import voc.workflows.workshop.project.slice_project;
import voc.workflows.workshop.voice_export;
import voc.workshop.emotion;

import voc.foundation.paths;
import voc.foundation.file_identity;
import voc.foundation.text;

namespace voc {
namespace {

// 每个快照仅撤下自己上次写出的、身份与最后写入时间仍匹配的文件。
// 清单里保存相对路径，不接受任意绝对路径或跨目录的删除请求。
class SliceInventory {
public:
    SliceInventory(std::string root, bool longcat)
        : root_(std::move(root)), longcat_(longcat),
          path_(path_join(root_, longcat ? ".mkvoc-longcat.files" : ".mkvoc-gsv.files")) {}

    void track(const std::string& name, const std::string& staged) {
        current_.emplace(name, file_identity(staged));
    }

    bool read_previous(std::string& error) {
        if (!path_exists(path_)) return true;
        std::ifstream input(to_path(path_), std::ios::binary);
        std::string line;
        if (!std::getline(input, line) || line != "mkvoc-slices-v1") {
            error = "无法识别切片归属清单：" + path_;
            return false;
        }
        while (std::getline(input, line)) {
            std::istringstream row(line);
            FileIdentity saved;
            std::string name;
            if (!(row >> std::quoted(name) >> saved.volume >> saved.id >> saved.bytes >> saved.modified) ||
                !owned_name(to_path(name)) || !previous_.emplace(name, saved).second) {
                error = "切片归属清单损坏：" + path_;
                return false;
            }
        }
        if (!input.eof() || previous_.empty()) {
            error = "读取切片归属清单失败：" + path_;
            return false;
        }
        return true;
    }

    bool includes_folder(const std::string& folder) const {
        return previous_.empty() || previous_.contains(path_join(folder, "from.txt"));
    }

    bool commit(StagedOutput& staged, SliceExportReport& report, std::string& error) {
        namespace fs = std::filesystem;
        std::ostringstream inventory;
        inventory << "mkvoc-slices-v1\n";
        std::set<std::string> keys;
        for (const auto& [name, stamp] : current_) {
            keys.insert(path_case_key(to_path(name).generic_wstring()));
            inventory << std::quoted(name) << ' ' << stamp.volume << ' ' << stamp.id << ' '
                      << stamp.bytes << ' ' << stamp.modified << '\n';
        }
        std::set<fs::path> old_dirs;
        if (!read_previous(error)) return false;
        for (const auto& [name, saved] : previous_) {
            const auto relative = to_path(name);
            if (keys.contains(path_case_key(relative.generic_wstring()))) continue;
            const auto final = path_join(root_, name);
            const auto actual = file_identity(final);
            if (!actual.id || actual.id != saved.id || actual.volume != saved.volume ||
                actual.bytes != saved.bytes || actual.modified != saved.modified) continue;
            std::error_code ec;
            const auto parent = fs::canonical(to_path(root_), ec);
            if (ec || actual.path != parent / relative) continue;
            staged.retire(final);
            if (longcat_) old_dirs.insert(actual.path.parent_path());
        }
        if (!staged.stage_text(path_, inventory.str(), error) || !staged.commit(error, &report.warnings)) return false;
        for (const auto& dir : old_dirs) {
            std::error_code ec;
            fs::remove(dir, ec);  // 只移除已空的目录，保留用户添加的文件。
        }
        return true;
    }

private:
    bool owned_name(const std::filesystem::path& name) const {
        if (name.has_root_path() || name.native().find(L':') != std::wstring::npos) return false;
        const auto stem = longcat_ ? name.parent_path() : name.stem();
        if (stem.empty() || stem.has_parent_path()) return false;
        std::wstring_view text = stem.native();
        if (longcat_) {
            if (!text.ends_with(L"ms")) return false;
            text.remove_suffix(2);
        } else if (name.has_parent_path() || name.extension() != L".wav") return false;
        const auto sep = text.rfind(L'_');
        const auto digits = [](std::wstring_view s) {
            return !s.empty() && s.find_first_not_of(L"0123456789") == std::wstring_view::npos;
        };
        if (sep == text.npos || !digits(text.substr(sep + 1))) return false;
        if (!longcat_) return true;
        if (!digits(text.substr(0, sep))) return false;
        const auto leaf = name.filename();
        return leaf == L"source.wav" || leaf == L"source.txt" || leaf == L"from.txt";
    }

    std::string root_;
    bool longcat_;
    std::string path_;
    std::map<std::string, FileIdentity> previous_;
    std::map<std::string, FileIdentity> current_;
};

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

// GSV slices.list 以竖线分隔、逐行读取（参见 annotate.cpp 的同一条校验）：
// 台词/说话人/语种里出现换行或竖线就会破坏清单结构，必须在写清单前拒绝。
bool has_manifest_separator(std::string_view text) {
    return text.find_first_of("\r\n|") != std::string_view::npos;
}

void record_failure(SliceExportReport& report, std::string path, std::string reason, std::string& error) {
    if (error.empty()) error = reason;
    ++report.failed;
    report.failures.push_back(SliceExportFailure{std::move(path), std::move(reason)});
}

std::string summary_message(const SliceExportReport& report) {
    if (report.failures.empty()) return "导出未提交";
    if (report.failures.size() == 1) return report.failures.front().reason;
    return std::format("{}（另有 {} 项失败）", report.failures.front().reason, report.failures.size() - 1);
}

void add_issue(SliceCut& cut, const char* code, const char* message, int severity) {
    for (const SliceIssue& issue : cut.issues)
        if (issue.code == code) return;
    cut.issues.push_back(SliceIssue{code, message, severity});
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
    SliceInventory inventory(role_dir, true);
    if (!inventory.read_previous(error)) return false;
    std::vector<SliceCut> imported;
    for (const auto& entry : list_directory(role_dir)) {
        if (!entry.directory || !inventory.includes_folder(entry.name)) continue;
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
    } else if (edit.action == SliceAction::EditText) {
        // 修改识别的文本：导出始终读 text；识别展示非空时同步为修订文本，避免界面和导出分叉。
        cut.text = trim_text(edit.text);
        if (!cut.recognized_text.empty()) cut.recognized_text = cut.text;
        cut.confirmed = true;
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
        const auto previous_text = trim_text(cut.text);
        cut.text = trim_text(edit.text);
        if (cut.text != previous_text && !cut.recognized_text.empty()) cut.recognized_text = cut.text;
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
    SliceExportReport report;
    const bool ok = export_longcat(root, char_name, error, report);
    if (!ok && error.empty()) error = summary_message(report);
    return ok;
}

bool SliceProject::export_longcat(const std::string& root, const std::string& char_name, std::string& error,
    SliceExportReport& report) const {
    report = {};
    if (!validate_export(error)) return false;
    const auto samples = this->samples();
    const std::string safe_char = sanitize_name(char_name.empty() ? character : char_name);
    const std::string base = path_join(root, safe_char);
    if (!ensure_tree(root)) {
        record_failure(report, root, "无法创建龙猫导出根目录：" + root, error);
        return false;
    }
    if (!ensure_tree(base)) {
        record_failure(report, base, "无法创建角色目录：" + base, error);
        return false;
    }
    std::vector<const SliceCut*> items;
    for (const SliceCut& cut : cuts)
        if (cut.end > cut.start) items.push_back(&cut);
    report.total = static_cast<int>(items.size());
    if (items.empty()) {
        error = "没有可导出的音频区间";
        return false;
    }

    const std::string source_name = audio.source_path.empty() ? std::string("audio") : path_filename(audio.source_path);
    // 全部切片先写临时文件；任一切片失败则整批放弃，上一个完整快照保持不变。
    StagedOutput staged;
    SliceInventory inventory(base, true);
    std::vector<std::string> created_dirs;
    for (const SliceCut* item : items) {
        const SliceCut& cut = *item;
        const std::size_t begin = static_cast<std::size_t>(sample(cut.start));
        const std::size_t end = static_cast<std::size_t>(sample(cut.end));
        if (end <= begin) continue;
        const std::string name = sanitize_name(std::to_string(cut.id) + "_" + std::to_string(static_cast<int>(cut.start * 1000)) + "ms");
        const std::string dir = path_join(base, name);
        const bool dir_existed = is_directory(dir);
        if (!ensure_directory(dir)) {
            record_failure(report, dir, "无法创建切片目录：" + dir, error);
            break;
        }
        if (!dir_existed) created_dirs.push_back(dir);
        try {
            std::vector<float> mono(samples.begin() + static_cast<std::ptrdiff_t>(begin),
                samples.begin() + static_cast<std::ptrdiff_t>(end));
            const std::string wav_final = path_join(dir, "source.wav");
            const std::string wav_staged = staged.staged_path(wav_final, error);
            if (wav_staged.empty()) {
                record_failure(report, dir, error, error);
                break;
            }
            vocsp::write_wav(wav_staged, mono, kEditRate);
            if (!staged.verify_staged(wav_final, error)) {
                record_failure(report, wav_final, error, error);
                break;
            }
            if (!staged.stage_text(path_join(dir, "source.txt"), cut.text, error)) {
                record_failure(report, path_join(dir, "source.txt"), error, error);
                break;
            }
            std::ostringstream from;
            from << "源: raw/" << safe_char << "/" << source_name << "\n"
                 << "时间: [" << std::fixed << std::setprecision(6) << cut.start << "s-" << cut.end << "s]\nsamples@24000=" << begin << "," << end
                 << (cut.approximate ? "\napproximate=1\n" : "\n")
                 << "情绪: 切片\n场景: 工作台\n对齐置信度: " << std::setprecision(2) << cut.confidence << "\n";
            if (cut.source_block > 0) from << "source_block=" << cut.source_block << "\n";
            if (!staged.stage_text(path_join(dir, "from.txt"), from.str(), error)) {
                record_failure(report, path_join(dir, "from.txt"), error, error);
                break;
            }
            for (const auto* leaf : {"source.wav", "source.txt", "from.txt"})
                inventory.track(path_join(name, leaf), staged.staged_path(path_join(dir, leaf), error));
        } catch (const std::exception& e) {
            record_failure(report, dir, std::string("导出龙猫切片失败：") + e.what(), error);
            break;
        }
        ++report.staged;
    }
    if (report.failed == 0) {
        const std::string cuts_path = path_join(base, "cuts.json");
        const std::string json = to_json_text(error);
        if (json.empty()) {
            record_failure(report, cuts_path, error.empty() ? "无法序列化切点快照" : error, error);
        } else if (!staged.stage_text(cuts_path, json, error)) {
            record_failure(report, cuts_path, error, error);
        } else if (!inventory.commit(staged, report, error)) {
            record_failure(report, base, error, error);
        } else {
            report.committed = true;
            report.manifest_written = true;
            report.staged = report.total;
        }
    }
    if (!report.committed) {
        staged.abandon();   // 清理本批临时文件；正式文件保持上一完整版本
        for (auto it = created_dirs.rbegin(); it != created_dirs.rend(); ++it) {
            std::error_code ignored;
            std::filesystem::remove(to_path(*it), ignored);
        }
    }
    return report.ok();
}

bool SliceProject::export_gsv(const std::string& root, const std::string& speaker, const std::string& lang,
    std::string& error) const {
    SliceExportReport report;
    const bool ok = export_gsv(root, speaker, lang, error, report);
    if (!ok && error.empty()) error = summary_message(report);
    return ok;
}

bool SliceProject::export_gsv(const std::string& root, const std::string& speaker, const std::string& lang,
    std::string& error, SliceExportReport& report) const {
    report = {};
    if (!validate_export(error)) return false;
    const auto samples = this->samples();
    if (!ensure_tree(root)) {
        record_failure(report, root, "无法创建 GSV 导出目录：" + root, error);
        return false;
    }
    const std::string language_value = lang.empty() ? language : lang;
    if (has_manifest_separator(speaker)) {
        record_failure(report, path_join(root, "slices.list"),
            "说话人包含清单分隔符（换行或竖线），请在切点面板修改角色名后再导出", error);
        return false;
    }
    if (has_manifest_separator(language_value)) {
        record_failure(report, path_join(root, "slices.list"),
            "语种包含清单分隔符（换行或竖线），请修改工程语种后再导出", error);
        return false;
    }
    std::vector<const SliceCut*> items;
    for (const SliceCut& cut : cuts)
        if (cut.end > cut.start) items.push_back(&cut);
    report.total = static_cast<int>(items.size());
    if (items.empty()) {
        error = "没有可导出的音频区间";
        return false;
    }

    // 音频与清单先全部写临时文件；任一失败整批放弃，避免留下与旧清单不一致的半套音频。
    StagedOutput staged;
    SliceInventory inventory(root, false);
    std::vector<std::string> rows;
    for (const SliceCut* item : items) {
        const SliceCut& cut = *item;
        const std::size_t begin = static_cast<std::size_t>(sample(cut.start));
        const std::size_t end = static_cast<std::size_t>(sample(cut.end));
        if (end <= begin) continue;
        const std::string wav_path = path_join(root, sanitize_name(speaker) + "_" + std::to_string(cut.id) + ".wav");
        if (has_manifest_separator(cut.text)) {
            record_failure(report, std::format("第 {} 段", cut.id),
                std::format("第 {} 段台词包含清单分隔符（换行或竖线），请在切点里修改后再导出", cut.id), error);
            break;
        }
        try {
            vocsp::AudioBuffer buffer;
            buffer.sample_rate = kEditRate;
            buffer.mono.assign(samples.begin() + static_cast<std::ptrdiff_t>(begin),
                samples.begin() + static_cast<std::ptrdiff_t>(end));
            vocsp::resample_sinc(buffer, 32000);
            const std::string wav_staged = staged.staged_path(wav_path, error);
            if (wav_staged.empty()) {
                record_failure(report, wav_path, error, error);
                break;
            }
            vocsp::write_wav(wav_staged, buffer.mono, buffer.sample_rate);
            if (!staged.verify_staged(wav_path, error)) {
                record_failure(report, wav_path, error, error);
                break;
            }
            inventory.track(path_filename(wav_path), wav_staged);
            rows.push_back(std::format("{}|{}|{}|{}", wav_path, speaker, language_value, cut.text));
        } catch (const std::exception& e) {
            record_failure(report, wav_path, std::string("导出 GSV 音频失败：") + e.what(), error);
            break;
        }
        ++report.staged;
    }
    if (report.failed == 0) {
        std::string list_text;
        for (const auto& row : rows) list_text += row + "\n";
        const std::string list_path = path_join(root, "slices.list");
        const std::string cuts_path = path_join(root, "cuts.json");
        const std::string json = to_json_text(error);
        if (json.empty()) {
            record_failure(report, cuts_path, error.empty() ? "无法序列化切点快照" : error, error);
        } else if (!staged.stage_text(list_path, list_text, error)) {
            record_failure(report, list_path, error, error);
        } else if (!staged.stage_text(cuts_path, json, error)) {
            record_failure(report, cuts_path, error, error);
        } else if (!inventory.commit(staged, report, error)) {
            record_failure(report, root, error, error);
        } else {
            report.committed = true;
            report.manifest_written = true;
            report.staged = report.total;
        }
    }
    if (!report.committed) staged.abandon();
    return report.ok();
}

bool SliceProject::export_voice_pack(const std::string& voices_root, const std::string& char_name,
    int& written, std::string& error) const {
    SliceExportReport report;
    const bool ok = export_voice_pack(voices_root, char_name, written, error, report);
    if (!ok && error.empty()) error = summary_message(report);
    return ok;
}

bool SliceProject::export_voice_pack(const std::string& voices_root, const std::string& char_name,
    int& written, std::string& error, SliceExportReport& report) const {
    written = 0;
    report = {};
    if (!validate_export(error)) return false;
    const auto samples = this->samples();
    const std::string safe_char = sanitize_name(char_name.empty() ? character : char_name);
    if (!ensure_tree(voices_root)) {
        record_failure(report, voices_root, "无法创建音色库目录：" + voices_root, error);
        return false;
    }
    std::vector<const SliceCut*> items;
    for (const SliceCut& cut : cuts)
        if (cut.end > cut.start) items.push_back(&cut);
    report.total = static_cast<int>(items.size());
    if (items.empty()) {
        error = "没有可导出的音频区间";
        return false;
    }
    constexpr int kHop = 2048;
    constexpr int kOffset = 3;
    std::map<std::string, int> counters;
    std::vector<std::string> created_dirs;
    // 每个音色包先写临时文件：profile.pt 写成功、文本全部写成功后才整批替换；
    // 任一项失败则整批放弃，不留下半成品音色包（旧包保持原样）。
    StagedOutput staged;
    for (const SliceCut* item : items) {
        const SliceCut& cut = *item;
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
            record_failure(report, voice_dir, "无法创建音色包目录：" + voice_dir, error);
            break;
        }
        created_dirs.push_back(voice_dir);
        try {
            const std::string profile_final = path_join(voice_dir, "profile.pt");
            const std::string profile_staged = staged.staged_path(profile_final, error);
            if (profile_staged.empty()) {
                record_failure(report, voice_dir, error, error);
                break;
            }
            const auto info = voc::longcat::profile::write_profile(chunk, kHop, kOffset, profile_staged);
            if (!staged.verify_staged(profile_final, error)) {
                record_failure(report, profile_final, error, error);
                break;
            }
            std::string verify_error;
            if (!voc::longcat::profile::verify_profile(profile_staged, info.frames, verify_error)) {
                record_failure(report, profile_final, name + "：profile.pt 校验失败：" + verify_error, error);
                break;
            }
            const std::string wav_final = path_join(voice_dir, "source.wav");
            const std::string wav_staged = staged.staged_path(wav_final, error);
            if (wav_staged.empty()) {
                record_failure(report, voice_dir, error, error);
                break;
            }
            vocsp::write_wav(wav_staged, chunk, kEditRate);
            if (!staged.verify_staged(wav_final, error)) {
                record_failure(report, wav_final, error, error);
                break;
            }
            if (!staged.stage_text(path_join(voice_dir, "source.txt"), cut.text + "\n", error)) {
                record_failure(report, path_join(voice_dir, "source.txt"), error, error);
                break;
            }
            const std::string source_name = audio.source_path.empty() ? std::string("audio") : path_filename(audio.source_path);
            std::ostringstream from;
            from << "源: raw/" << safe_char << "/" << source_name << "\n"
                 << "时间: [" << std::fixed << std::setprecision(6) << cut.start << "s-" << cut.end << "s]\nsamples@24000=" << begin << "," << end
                 << (cut.approximate ? "\napproximate=1\n" : "\n")
                 << "情绪: " << tag.emotion << "\n场景: " << tag.scene
                 << "\n对齐置信度: " << std::setprecision(2) << cut.confidence << "\n";
            if (cut.source_block > 0) from << "source_block=" << cut.source_block << "\n";
            from << "valid_samples=" << chunk.size() << "\npadding_samples=" << info.padding_samples << "\n";
            if (!staged.stage_text(path_join(voice_dir, "from.txt"), from.str(), error)) {
                record_failure(report, path_join(voice_dir, "from.txt"), error, error);
                break;
            }
        } catch (const std::exception& e) {
            record_failure(report, voice_dir, name + "：" + e.what(), error);
            break;
        }
        ++report.staged;
    }
    if (report.failed == 0) {
        if (!staged.commit(error, &report.warnings)) {
            record_failure(report, voices_root, error, error);
        } else {
            report.committed = true;
            report.manifest_written = true;
            report.staged = report.total;
            written = report.total;
        }
    }
    if (!report.committed) {
        staged.abandon();
        for (auto it = created_dirs.rbegin(); it != created_dirs.rend(); ++it) {
            std::error_code ignored;
            std::filesystem::remove(to_path(*it), ignored);
        }
    }
    return report.ok();
}

} // namespace voc
