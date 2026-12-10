#include "gsv/i18n.hpp"
#include "lib/training/synthesis/gsv/common/train/annotate.hpp"
#include "lib/training/synthesis/gsv/common/train/annotate_window.hpp"
#include <gsv/data_tools.h>

#include "core/audio_decode.hpp"
#include "core/log.hpp"
#include "core/utf8.hpp"
#include "core/wav.hpp"
#include "pipeline/audio_resample.hpp"
#include "rvc/io/audio_encoder.hpp"

#include <boost/json.hpp>
#include <windows.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cwchar>
#include <filesystem>
#include <format>
#include <fstream>
#include <memory>
#include <optional>
#include <print>
#include <ranges>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace gsv::train {
namespace {

namespace fs = std::filesystem;
namespace json = boost::json;

struct FileVersion {
    fs::file_time_type modified;
    std::uintmax_t size;
    bool operator==(const FileVersion&) const = default;
};

FileVersion file_version(const fs::path& path) {
    return {fs::last_write_time(path), fs::file_size(path)};
}

struct Options {
    fs::path input;
    fs::path output;
    fs::path audio_root;
    fs::path audio_out;
    std::string operation = "list";
    std::string path_key = "wav_path";
    std::string text_key = "text";
    std::optional<std::string> text;
    std::vector<std::size_t> rows;
    std::size_t start = 1;
    std::size_t count = 10;
    double split_at = 0;
    double gap = 0;
    bool in_place = false;
    std::optional<FileVersion> manifest_version;
};

struct Row {
    std::string audio;
    std::string text;
    std::string speaker;
    std::string language;
    json::object fields;
    fs::path draft_audio;
    std::optional<FileVersion> audio_version;
};

// Split and merge create a private output directory. Roll back only the files created here.
class AudioEdits {
public:
    explicit AudioEdits(const fs::path& directory) : directory_(fs::absolute(directory)) {
        if (!fs::create_directory(directory_)) throw std::runtime_error(gsv::i18n::gsv_caption("音频输出目录已存在"));
    }

    ~AudioEdits() {
        if (committed) return;
        std::error_code ignored;
        for (const auto& file : files_) fs::remove(file, ignored);
        fs::remove(directory_, ignored);
    }

    std::string write(std::string_view name, std::span<const float> samples, int rate) {
        const auto path = directory_ / utf8::to_path(name);
        files_.push_back(path);
        core::write_wav_pcm16(path, samples, samples.size(), {rate, 1});
        return utf8::to_utf8(path);
    }

    bool committed = false;

private:
    fs::path directory_;
    std::vector<fs::path> files_;
};

template <typename T>
T number(std::string_view value, std::string_view flag) {
    T n{};
    const auto [p, error] = std::from_chars(value.data(), value.data() + value.size(), n);
    if (error != std::errc{} || p != value.data() + value.size() || !std::isfinite(n)) {
        throw std::invalid_argument(std::format("{} 数值无效", flag));
    }
    return n;
}

bool json_lines(const fs::path& path) {
    return path.extension() == L".json" || path.extension() == L".jsonl";
}

Row parse_row(const std::string& line, const Options& options) {
    Row row;
    if (json_lines(options.input)) {
        auto parsed = json::parse(line);
        row.fields = std::move(parsed.as_object());
        const auto& audio = row.fields.at(options.path_key).as_string();
        const auto& text = row.fields.at(options.text_key).as_string();
        row.audio.assign(audio.data(), audio.size());
        row.text.assign(text.data(), text.size());
    } else {
        const auto first = line.find('|');
        const auto second = first == line.npos ? line.npos : line.find('|', first + 1);
        const auto third = second == line.npos ? line.npos : line.find('|', second + 1);
        if (third == line.npos) throw std::runtime_error("需要 音频|说话人|语种|文本");
        row.audio = line.substr(0, first);
        row.speaker = line.substr(first + 1, second - first - 1);
        row.language = line.substr(second + 1, third - second - 1);
        row.text = line.substr(third + 1);
    }
    if (row.audio.empty() || row.audio.find('\0') != row.audio.npos) throw std::runtime_error(gsv::i18n::gsv_caption("音频路径无效"));
    return row;
}

std::vector<Row> read_rows(const Options& options) {
    std::ifstream input(options.input, std::ios::binary);
    if (!input) throw std::runtime_error(gsv::i18n::gsv_caption("无法打开标注清单"));
    std::vector<Row> rows;
    std::string line;
    std::size_t line_no = 0;
    while (std::getline(input, line)) {
        if (++line_no == 1 && line.starts_with("\xef\xbb\xbf")) line.erase(0, 3);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        try {
            rows.push_back(parse_row(line, options));
        } catch (const std::exception& error) {
            throw std::runtime_error(gsv::i18n::gsv_format("清单第 {} 行无效: {}", line_no, error.what()));
        }
    }
    if (input.bad()) throw std::runtime_error(gsv::i18n::gsv_caption("读取标注清单失败"));
    return rows;
}

std::string serialize_row(const Row& row, const Options& options) {
    if (!json_lines(options.input)) {
        if (row.text.find_first_of("\r\n|") != row.text.npos || row.audio.find_first_of("\r\n|") != row.audio.npos) {
            throw std::invalid_argument(gsv::i18n::gsv_caption(".list 的音频路径和文本不能包含换行或竖线"));
        }
        return std::format("{}|{}|{}|{}", row.audio, row.speaker, row.language, row.text);
    }
    auto fields = row.fields;
    fields[options.path_key] = row.audio;
    fields[options.text_key] = row.text;
    return json::serialize(fields);
}

fs::path resolve_audio(const std::string& value, const Options& options) {
    const auto path = utf8::to_path(value);
    if (!options.audio_root.empty()) return fs::absolute(options.audio_root / path.filename());
    if (path.is_absolute() || fs::is_regular_file(path)) return fs::absolute(path);
    return fs::absolute(options.input.parent_path() / path);
}

fs::path audio_for_edit(const Row& row, const Options& options) {
    return row.draft_audio.empty() ? resolve_audio(row.audio, options) : row.draft_audio;
}

fs::path next_split_path(const fs::path& source, const std::vector<Row>& rows) {
    for (std::size_t i = 0;; ++i) {
        const auto candidate = source.parent_path() / std::format(L"{}_{:02}.wav", source.stem().wstring(), i);
        if (!fs::exists(candidate) && std::ranges::none_of(rows, [&](const Row& row) {
                return _wcsicmp(utf8::to_path(row.audio).c_str(), candidate.c_str()) == 0;
            })) return candidate;
    }
}

std::vector<float> to_rate(core::DecodedAudio sound, int rate) {
    if (sound.samples.empty()) throw std::runtime_error(gsv::i18n::gsv_caption("音频为空"));
    if (std::ranges::any_of(sound.samples, [](float sample) { return !std::isfinite(sample); })) {
        throw std::runtime_error(gsv::i18n::gsv_caption("音频包含非有限采样值"));
    }
    if (sound.sample_rate == rate) return std::move(sound.samples);
    const auto input = torch::from_blob(sound.samples.data(), {1, static_cast<std::int64_t>(sound.samples.size())},
                                       torch::kFloat32);
    const auto resampled = pipeline::resample_torchaudio(input, sound.sample_rate, rate).contiguous();
    const auto* data = resampled.data_ptr<float>();
    return {data, data + resampled.numel()};
}

void write_rows(const std::vector<Row>& rows, const Options& options) {
    std::vector<std::string> lines;
    lines.reserve(rows.size());
    for (const auto& row : rows) lines.push_back(serialize_row(row, options));
    if (options.output.has_parent_path()) fs::create_directories(options.output.parent_path());
    std::ofstream output(options.output, std::ios::binary | std::ios::noreplace);
    if (!output) throw std::runtime_error(gsv::i18n::gsv_caption("无法创建新清单，检查路径或已有同名文件"));
    for (const auto& line : lines) output << line << '\n';
    output.close();
    if (output.fail()) {
        std::error_code ignored;
        fs::remove(options.output, ignored);
        throw std::runtime_error(gsv::i18n::gsv_caption("写入标注清单失败"));
    }
}

void split_row(std::vector<Row>& rows, const Options& options, AudioEdits& edited) {
    const auto index = options.rows.front();
    auto right = rows[index];
    const auto path = audio_for_edit(right, options);
    if (options.in_place && right.draft_audio.empty()) rows[index].audio_version = file_version(path);
    const auto sound = core::decode_audio(path);
    const auto cut = options.split_at * sound.sample_rate;
    if (cut < 1 || cut >= static_cast<double>(sound.samples.size())) {
        throw std::invalid_argument(gsv::i18n::gsv_caption("切分点必须落在音频内部"));
    }
    const auto samples = std::span<const float>(sound.samples);
    if (std::ranges::any_of(samples, [](float sample) { return !std::isfinite(sample); })) {
        throw std::runtime_error(gsv::i18n::gsv_caption("音频包含非有限采样值"));
    }
    const auto at = static_cast<std::size_t>(cut);
    auto first = edited.write("split_01.wav", samples.first(at), sound.sample_rate);
    auto second = edited.write("split_02.wav", samples.subspan(at), sound.sample_rate);
    if (options.in_place) {
        right.audio = utf8::to_utf8(next_split_path(utf8::to_path(right.audio), rows));
        right.draft_audio = utf8::to_path(second);
        right.audio_version.reset();
        rows[index].draft_audio = utf8::to_path(first);
    } else {
        rows[index].audio = std::move(first);
        right.audio = std::move(second);
    }
    rows.insert(rows.begin() + index + 1, std::move(right));
}

void merge_rows(std::vector<Row>& rows, const Options& options, AudioEdits& edited) {
    auto& merged = rows[options.rows.front()];
    if (options.in_place && merged.draft_audio.empty()) merged.audio_version = file_version(audio_for_edit(merged, options));
    std::vector<float> combined;
    std::string text;
    int rate = 0;
    for (const auto index : options.rows) {
        const auto& row = rows[index];
        auto sound = core::decode_audio(audio_for_edit(row, options));
        if (rate == 0) rate = sound.sample_rate;
        else combined.resize(combined.size() + static_cast<std::size_t>(options.gap * rate), 0.0f);
        const auto samples = to_rate(std::move(sound), rate);
        combined.insert(combined.end(), samples.begin(), samples.end());
        text += row.text;
    }
    auto clip = edited.write("merged.wav", combined, rate);
    if (options.in_place) merged.draft_audio = utf8::to_path(clip);
    else merged.audio = std::move(clip);
    merged.text = std::move(text);
    for (auto i = options.rows.size(); i > 1; --i) rows.erase(rows.begin() + options.rows[i - 1]);
}

void resolve_row_paths(std::vector<Row>& rows, Options& options) {
    for (auto& row : rows) row.audio = utf8::to_utf8(resolve_audio(row.audio, options));
    options.audio_root.clear();
}

// Stage each file on its destination volume and retain its previous contents until the manifest is installed.
class SourceWriteback {
public:
    ~SourceWriteback() {
        for (auto& item : items_ | std::views::reverse) {
            if (item.installed && !committed_) {
                if (item.previous) {
                    if (!MoveFileExW(item.backup.c_str(), item.target.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
                        log::error("恢复源文件失败，原件在 {}", utf8::to_utf8(item.backup));
                        continue;
                    }
                } else {
                    std::error_code error;
                    fs::remove(item.target, error);
                    if (error) log::error("移除未发布的分段失败: {}", utf8::to_utf8(item.target));
                }
            }
            std::error_code ignored;
            fs::remove(item.staged, ignored);
            fs::remove(item.backup, ignored);
            fs::remove(item.directory, ignored);
        }
    }

    fs::path stage(const fs::path& path, std::optional<FileVersion> previous) {
        const auto target = fs::weakly_canonical(path);
        if (std::ranges::any_of(items_, [&](const auto& item) { return _wcsicmp(target.c_str(), item.target.c_str()) == 0; })) {
            throw std::invalid_argument(gsv::i18n::gsv_caption("多个条目同时写回同一文件"));
        }
        const auto directory = target.parent_path() / (target.filename().wstring() + L".voc-writeback");
        const auto staged = directory / (L"draft" + target.extension().wstring());
        if (!fs::create_directory(directory)) throw std::runtime_error(gsv::i18n::gsv_caption("该文件的标注写回目录已存在: ") + utf8::to_utf8(directory));
        items_.push_back({target, directory, staged, directory / L"previous", previous});
        if (previous) {
            check_version(items_.back());
            fs::copy_file(target, items_.back().backup);
        }
        return staged;
    }

    void commit() {
        for (const auto& item : items_) check_version(item);
        for (auto& item : items_) {
            const DWORD flags = MOVEFILE_WRITE_THROUGH | (item.previous ? MOVEFILE_REPLACE_EXISTING : 0);
            if (!MoveFileExW(item.staged.c_str(), item.target.c_str(), flags)) {
                throw std::system_error(GetLastError(), std::system_category(), "写回标注文件");
            }
            item.installed = true;
        }
        committed_ = true;
    }

private:
    struct Item {
        fs::path target, directory, staged, backup;
        std::optional<FileVersion> previous;
        bool installed = false;
    };
    static void check_version(const Item& item) {
        const auto current = fs::exists(item.target) ? std::optional{file_version(item.target)} : std::nullopt;
        if (current != item.previous) throw std::runtime_error(gsv::i18n::gsv_caption("文件已被其他程序修改: ") + utf8::to_utf8(item.target));
    }
    std::vector<Item> items_;
    bool committed_ = false;
};

void write_in_place(const std::vector<Row>& rows, const Options& options) {
    SourceWriteback changes;
    for (const auto& row : rows) {
        if (row.draft_audio.empty()) continue;
        const auto target = utf8::to_path(row.audio);
        auto draft = changes.stage(target, row.audio_version);
        if (core::is_wav_path(target)) {
            fs::copy_file(row.draft_audio, draft);
        } else {
            auto extension = utf8::to_utf8(target.extension());
            if (!extension.empty()) extension.erase(0, 1);
            const auto format = rvc::io::parse_audio_format(extension);
            if (!format) throw std::invalid_argument(gsv::i18n::gsv_caption("原路径写回支持 WAV、FLAC、MP3 和 M4A"));
            auto audio = core::decode_audio(row.draft_audio);
            const auto samples = torch::from_blob(audio.samples.data(),
                {static_cast<std::int64_t>(audio.samples.size())}, torch::kFloat32);
            const auto result = rvc::io::write_audio_file(draft, samples, audio.sample_rate, {.format = *format});
            if (!result) throw std::runtime_error(result.error());
        }
    }
    auto draft = options;
    draft.output = changes.stage(options.input, options.manifest_version);
    write_rows(rows, draft);
    changes.commit();
}

class AnnotationSession {
public:
    AnnotationSession(Options options, std::vector<Row> rows) : options_(std::move(options)), rows_(std::move(rows)) {
        if (options_.in_place) options_.output = fs::absolute(options_.input);
        else if (options_.output.empty() || fs::exists(options_.output) ||
            json_lines(options_.input) != json_lines(options_.output)) {
            throw std::invalid_argument("标注窗口需要 --out 指定一个同格式的新清单");
        }
        options_.output = fs::absolute(options_.output);
        if (options_.audio_out.empty()) {
            options_.audio_out = options_.output;
            options_.audio_out += L".clips";
        }
        resolve_row_paths(rows_, options_);
    }

    ~AnnotationSession() {
        pending_.clear();
        if (created_audio_root_) {
            std::error_code ignored;
            fs::remove(options_.audio_out, ignored);
        }
    }

    bool run(void* owner_window = nullptr) {
        AnnotationWindowModel model;
        model.size = [&] { return rows_.size(); };
        model.audio = [&](std::size_t row) { return resolve_audio(rows_.at(row).audio, options_); };
        model.playback_audio = [&](std::size_t row) { return audio_for_edit(rows_.at(row), options_); };
        model.text = [&](std::size_t row) { return rows_.at(row).text; };
        model.set_text = [&](std::size_t row, std::string text) {
            auto& previous = rows_.at(row).text;
            if (previous != text) {
                previous = std::move(text);
                dirty_ = true;
            }
        };
        model.erase = [&](const std::vector<std::size_t>& indices) {
            for (auto it = indices.rbegin(); it != indices.rend(); ++it) rows_.erase(rows_.begin() + *it);
            dirty_ = true;
        };
        model.split = [&](std::size_t row, double seconds) {
            edit_audio({row}, [&](auto& next, auto& options, auto& clips) {
                options.split_at = seconds;
                split_row(next, options, clips);
            });
        };
        model.merge = [&](const std::vector<std::size_t>& indices, double seconds) {
            edit_audio(indices, [&](auto& next, auto& options, auto& clips) {
                options.gap = seconds;
                merge_rows(next, options, clips);
            });
        };
        model.save = [&] { save(); };
        model.unsaved = [&] { return dirty_; };
        show_annotation_window(std::move(model), options_.start - 1, options_.count, owner_window);
        return saved_;
    }

private:
    template <typename Edit>
    void edit_audio(const std::vector<std::size_t>& indices, Edit edit) {
        if (fs::create_directories(options_.audio_out)) created_audio_root_ = true;
        auto directory = options_.audio_out / std::to_wstring(++audio_sequence_);
        while (fs::exists(directory)) directory = options_.audio_out / std::to_wstring(++audio_sequence_);
        auto clips = std::make_unique<AudioEdits>(directory);
        auto next = rows_;
        auto options = options_;
        options.rows = indices;
        edit(next, options, *clips);
        pending_.push_back(std::move(clips));
        rows_.swap(next);
        dirty_ = true;
    }

    void save() {
        if (saved_ && !dirty_) return;
        if (options_.in_place) {
            write_in_place(rows_, options_);
            options_.manifest_version = file_version(options_.input);
            for (auto& row : rows_) {
                row.draft_audio.clear();
                row.audio_version.reset();
            }
            pending_.clear();
            saved_ = true;
            dirty_ = false;
            log::info("已写回 {} 条标注", rows_.size());
            return;
        }
        const auto parent = options_.output.parent_path();
        fs::create_directories(parent);
        auto staging = options_.output;
        staging += std::format(L".saving-{}", GetCurrentProcessId());
        if (!fs::create_directory(staging)) throw std::runtime_error(gsv::i18n::gsv_caption("无法创建标注保存目录"));
        auto draft = options_;
        draft.output = staging / L"manifest";
        const auto cleanup = [&] {
            std::error_code ignored;
            fs::remove(draft.output, ignored);
            fs::remove(staging, ignored);
        };
        try {
            write_rows(rows_, draft);
            const DWORD flags = MOVEFILE_WRITE_THROUGH | (saved_ ? MOVEFILE_REPLACE_EXISTING : 0);
            if (!MoveFileExW(draft.output.c_str(), options_.output.c_str(), flags)) {
                throw std::system_error(GetLastError(), std::system_category(), "保存标注");
            }
        } catch (...) {
            cleanup();
            throw;
        }
        cleanup();
        for (auto& edit : pending_) edit->committed = true;
        pending_.clear();
        saved_ = true;
        dirty_ = false;
        log::info("已写出 {} 条标注", rows_.size());
    }

    Options options_;
    std::vector<Row> rows_;
    std::vector<std::unique_ptr<AudioEdits>> pending_;
    std::size_t audio_sequence_ = 0;
    bool created_audio_root_ = false;
    bool dirty_ = false;
    bool saved_ = false;
};

int run_annotation(Options options) {
    if (options.input.empty() || options.path_key.empty() || options.text_key.empty() ||
        options.path_key == options.text_key || options.start == 0 || options.count == 0) {
        throw std::invalid_argument("需要输入清单、不同的 JSON 字段和正数页码参数");
    }
    if (options.in_place && (!options.output.empty() || options.operation == "list")) {
        throw std::invalid_argument("--in-place 用于编辑操作，不能同时指定 --out");
    }
    options.input = fs::absolute(options.input);
    if (options.in_place) options.manifest_version = file_version(options.input);
    auto rows = read_rows(options);
    if (options.operation == "gui") {
        AnnotationSession(std::move(options), std::move(rows)).run();
        return 0;
    }
    if (options.operation == "list") {
        const auto first = std::min(options.start - 1, rows.size());
        const auto end = first + std::min(options.count, rows.size() - first);
        for (auto index = first; index < end; ++index) {
            std::println("{}\t{}\t{}", index + 1, rows[index].audio, rows[index].text);
        }
        return 0;
    }
    if (!options.in_place && (options.output.empty() || fs::exists(options.output) ||
        json_lines(options.input) != json_lines(options.output))) {
        throw std::invalid_argument("请指定同格式的新输出清单 --out");
    }
    std::ranges::sort(options.rows);
    options.rows.erase(std::unique(options.rows.begin(), options.rows.end()), options.rows.end());
    if (options.rows.empty() || options.rows.front() == 0 || options.rows.back() > rows.size()) {
        throw std::invalid_argument("需要有效的 --row（从 1 开始）");
    }
    for (auto& index : options.rows) --index;
    // Open edited manifests from a different directory without changing clip resolution.
    resolve_row_paths(rows, options);
    if (options.in_place && options.audio_out.empty()) {
        options.audio_out = fs::temp_directory_path() / std::format(L"voc-annotation-{}", GetCurrentProcessId());
    }

    std::optional<AudioEdits> edits;
    if (options.operation == "set" && options.rows.size() == 1 && options.text) {
        rows[options.rows.front()].text = *options.text;
    } else if (options.operation == "delete") {
        for (auto it = options.rows.rbegin(); it != options.rows.rend(); ++it) rows.erase(rows.begin() + *it);
    } else if (options.operation == "split" && options.rows.size() == 1 && !options.audio_out.empty()) {
        edits.emplace(options.audio_out);
        split_row(rows, options, *edits);
    } else if (options.operation == "merge" && options.rows.size() > 1 && !options.audio_out.empty() &&
               options.gap >= 0 && options.gap <= 2) {
        edits.emplace(options.audio_out);
        merge_rows(rows, options, *edits);
    } else {
        throw std::invalid_argument("标注操作或参数无效，参见 --annotate --help");
    }
    if (options.in_place) write_in_place(rows, options);
    else {
        write_rows(rows, options);
        if (edits) edits->committed = true;
    }
    log::info("已写出 {} 条标注", rows.size());
    return 0;
}

}  // namespace

bool run_annotation_editor(const AnnotationOptions& request, void* owner_window) {
    if (request.input.empty() || request.page_size == 0) {
        throw std::invalid_argument(gsv::i18n::gsv_caption("需要输入标注清单和每页条数"));
    }
    Options options;
    options.input = fs::absolute(request.input);
    options.output = request.output;
    options.audio_root = request.audio_root;
    options.audio_out = request.audio_out;
    options.count = request.page_size;
    options.in_place = request.in_place;
    if (options.in_place) options.manifest_version = file_version(options.input);
    auto rows = read_rows(options);
    return AnnotationSession(std::move(options), std::move(rows)).run(owner_window);
}

void print_annotate_usage() {
    std::println("  gsv_infer --annotate --input <.list 或 JSONL> [--op list --start 1 --count 10]");
    std::println("      --op set --row <行号> --text <文本> --out <新清单>");
    std::println("      --op delete --row <行号> [--row <行号>] --out <新清单>");
    std::println("      --op split --row <行号> --split-at <秒> --audio-out <新目录> --out <新清单>");
    std::println("      --op merge --row <行号> --row <行号> [--gap <秒>] --audio-out <新目录> --out <新清单>");
    std::println("      --op gui --out <新清单> [--audio-out <目录>] 打开交互标注窗口");
    std::println("      [--audio-root <音频目录>] [--path-key wav_path] [--text-key text]");
    std::println("      --in-place 替换 --out，将清单和编辑过的音频写回原路径。--audio-out 可省略");
}

int run_annotate_cli(std::span<char*> args) {
    Options options;
    try {
        for (std::size_t i = 0; i < args.size(); ++i) {
            const std::string_view flag = args[i];
            if (flag == "--help" || flag == "-h") {
                print_annotate_usage();
                return 0;
            }
            if (flag == "--in-place") {
                options.in_place = true;
                continue;
            }
            if (++i == args.size()) throw std::invalid_argument(std::format("{} 需要一个值", flag));
            const std::string_view value = args[i];
            if (flag == "--input") options.input = utf8::to_path(value);
            else if (flag == "--out") options.output = utf8::to_path(value);
            else if (flag == "--audio-root") options.audio_root = utf8::to_path(value);
            else if (flag == "--audio-out") options.audio_out = utf8::to_path(value);
            else if (flag == "--op") options.operation = value;
            else if (flag == "--text") options.text = value;
            else if (flag == "--text-key") options.text_key = value;
            else if (flag == "--path-key") options.path_key = value;
            else if (flag == "--row") options.rows.push_back(number<std::size_t>(value, flag));
            else if (flag == "--start") options.start = number<std::size_t>(value, flag);
            else if (flag == "--count") options.count = number<std::size_t>(value, flag);
            else if (flag == "--gap") options.gap = number<double>(value, flag);
            else if (flag == "--split-at") options.split_at = number<double>(value, flag);
            else throw std::invalid_argument(std::format("未知标注参数: {}", flag));
        }
        return run_annotation(std::move(options));
    } catch (const std::invalid_argument& error) {
        log::error("{}", error.what());
        return 2;
    } catch (const std::exception& error) {
        log::error("标注失败: {}", error.what());
        return 1;
    }
}

}  // namespace gsv::train
