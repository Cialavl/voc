#include "rvc/index/index_match.hpp"

#include "rvc/core/utf8_path.hpp"

#include <algorithm>
#include <cctype>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

namespace rvc::index {
namespace {

namespace fs = std::filesystem;

char ascii_lower(char value) {
    if (value >= 'A' && value <= 'Z') {
        return static_cast<char>(value - 'A' + 'a');
    }
    return value;
}

std::string lower_ascii(std::string_view text) {
    std::string out(text);
    std::ranges::transform(out, out.begin(), ascii_lower);
    return out;
}

/// std::filesystem::path → UTF-8 std::string（中文路径必须走 u8string）。
std::string to_utf8(const fs::path& path) {
    const auto text = path.u8string();
    return std::string(reinterpret_cast<const char*>(text.c_str()), text.size());
}

/// UTF-8 → path（中文路径不能用 fs::path(std::string)，会被当 ANSI 解读）。
fs::path to_path(std::string_view text) {
    return rvc::core::utf8_path(text);
}

/// 去掉目录部分，只留文件名。
std::string_view file_name_of(std::string_view path) {
    const std::size_t separator = path.find_last_of("/\\");
    if (separator == std::string_view::npos) {
        return path;
    }
    return path.substr(separator + 1);
}

/// Python os.path.splitext(name)[0]：去掉最后一个 '.' 及其后缀（不含路径分隔符）。
std::string_view stem_of(std::string_view name) {
    const std::size_t dot = name.find_last_of('.');
    if (dot == std::string_view::npos || dot == 0) {
        return name;
    }
    return name.substr(0, dot);
}

bool all_digits(std::string_view text) {
    if (text.empty()) {
        return false;
    }
    return std::ranges::all_of(text, [](char c) { return std::isdigit(static_cast<unsigned char>(c)) != 0; });
}

std::optional<int64_t> parse_int(std::string_view digits) {
    int64_t value = 0;
    for (const char c : digits) {
        const int digit = c - '0';
        if (value > (INT64_MAX - digit) / 10) {
            return std::nullopt;
        }
        value = value * 10 + digit;
    }
    return value;
}

/// 解析索引名末尾的 _spkid<N>（官方 re.search(r"_spkid(\d+)$", index_stem, re.IGNORECASE)）。
std::optional<int64_t> speaker_suffix_of(std::string_view index_stem) {
    const std::size_t separator = index_stem.find_last_of('_');
    if (separator == std::string_view::npos) {
        return std::nullopt;
    }
    std::string_view tail = index_stem.substr(separator + 1);
    constexpr std::string_view kMarker = "spkid";
    if (tail.size() <= kMarker.size()) {
        return std::nullopt;
    }
    for (std::size_t i = 0; i < kMarker.size(); ++i) {
        if (ascii_lower(tail[i]) != kMarker[i]) {
            return std::nullopt;
        }
    }
    const std::string_view digits = tail.substr(kMarker.size());
    if (!all_digits(digits)) {
        return std::nullopt;
    }
    return parse_int(digits);
}

/// 官方 score 的第 4 项 -os.path.getmtime(path)：数值越大（更新）越优先。
int64_t mtime_key(const fs::path& path) {
    std::error_code error;
    const auto stamp = fs::last_write_time(path, error);
    if (error) {
        return 0;
    }
    return static_cast<int64_t>(stamp.time_since_epoch().count());
}

}  // namespace

std::string experiment_name_from_model(std::string_view model_path) {
    if (model_path.empty()) {
        return {};
    }
    std::string_view experiment = stem_of(file_name_of(model_path));
    // 官方 re.sub(r"_e\d+_s\d+$", "", stem, flags=re.IGNORECASE)：
    //   ..._e123_s45 → 剥掉 _e123_s45；逐段从右往左校验。
    const auto strip_suffix = [](std::string_view text) -> std::optional<std::string_view> {
        const std::size_t last = text.find_last_of('_');
        if (last == std::string_view::npos) {
            return std::nullopt;
        }
        const std::string_view step = text.substr(last + 1);  // "s45"
        if (step.size() < 2 || ascii_lower(step.front()) != 's' || !all_digits(step.substr(1))) {
            return std::nullopt;
        }
        const std::string_view prefix = text.substr(0, last);  // "..._e123"
        const std::size_t previous = prefix.find_last_of('_');
        if (previous == std::string_view::npos) {
            return std::nullopt;
        }
        const std::string_view epoch = prefix.substr(previous + 1);  // "e123"
        if (epoch.size() < 2 || ascii_lower(epoch.front()) != 'e' || !all_digits(epoch.substr(1))) {
            return std::nullopt;
        }
        return prefix.substr(0, previous);
    };
    if (const auto stripped = strip_suffix(experiment); stripped.has_value()) {
        experiment = *stripped;
    }
    return std::string(experiment);
}

std::filesystem::path resolve_added_index_path(const std::filesystem::path& path) {
    const std::string name = to_utf8(path.filename());
    const std::size_t position = name.find("trained");
    if (position == std::string::npos || path.parent_path().empty()) {
        if (position == std::string::npos) {
            return path;
        }
    }
    std::string replaced = name;
    replaced.replace(position, std::string_view("trained").size(), "added");
    const fs::path parent = path.parent_path();
    return parent.empty() ? to_path(replaced) : parent / to_path(replaced);
}

IndexMatch find_matching_index(std::string_view model_path, const IndexMatchOptions& options) {
    IndexMatch result;
    const std::string model_stem = std::string(stem_of(file_name_of(model_path)));
    result.experiment = experiment_name_from_model(model_path);
    if (result.experiment.empty()) {
        return result;
    }
    const std::string lower_experiment = lower_ascii(result.experiment);
    const std::string lower_model_stem = lower_ascii(model_stem);
    const std::string standard_added_prefix = lower_experiment + "_added_";
    const std::string standard_version_v1 = "_" + lower_experiment + "_v1";
    const std::string standard_version_v2 = "_" + lower_experiment + "_v2";
    const std::optional<int64_t> target_speaker = options.speaker_id;

    using Score = std::tuple<int, int, int, int64_t, std::string>;
    std::optional<Score> best_score;

    for (std::size_t root_index = 0; root_index < options.roots.size(); ++root_index) {
        std::error_code error;
        const fs::path& root = options.roots[root_index];
        if (!fs::is_directory(root, error)) {
            continue;
        }
        fs::recursive_directory_iterator iterator(root,
                                                  fs::directory_options::skip_permission_denied, error);
        const fs::recursive_directory_iterator end;
        for (; iterator != end; iterator.increment(error)) {
            if (error) {
                break;
            }
            std::error_code entry_error;
            if (!iterator->is_regular_file(entry_error)) {
                continue;
            }
            const fs::path& path = iterator->path();
            const std::string name = to_utf8(path.filename());
            const std::string lower_name = lower_ascii(name);
            constexpr std::string_view kExtension = ".index";
            if (lower_name.size() <= kExtension.size() ||
                lower_name.compare(lower_name.size() - kExtension.size(), kExtension.size(), kExtension) != 0) {
                continue;
            }
            if (lower_name.find("trained") != std::string::npos) {
                continue;
            }
            const std::string index_stem = name.substr(0, name.size() - kExtension.size());
            const std::optional<int64_t> indexed_speaker = speaker_suffix_of(index_stem);
            if (!target_speaker.has_value() && indexed_speaker.has_value()) {
                continue;
            }
            if (target_speaker.has_value() && indexed_speaker.has_value() &&
                *indexed_speaker != *target_speaker) {
                continue;
            }
            const std::string lower_index = lower_ascii(index_stem);
            const bool standard_match = lower_index.starts_with(standard_added_prefix) ||
                                        lower_index.find(standard_version_v1) != std::string::npos ||
                                        lower_index.find(standard_version_v2) != std::string::npos;
            const bool exact_model_match = !lower_model_stem.empty() &&
                                           lower_index.find(lower_model_stem) != std::string::npos;
            if (!standard_match && !exact_model_match) {
                continue;
            }
            const bool speaker_equal =
                (indexed_speaker.has_value() && target_speaker.has_value() &&
                 *indexed_speaker == *target_speaker) ||
                (!indexed_speaker.has_value() && !target_speaker.has_value());
            const Score score{
                speaker_equal ? 0 : 1,
                standard_match ? 0 : 1,
                root_index == 0 ? 0 : 1,          // 官方 roots[0] = outside_index_root 优先
                -mtime_key(path),                 // 官方 -os.path.getmtime(path)：越新越优先
                lower_ascii(to_utf8(path))};      // 官方 path.lower() 兜底（确定性）
            if (!best_score.has_value() || score < *best_score) {
                best_score = score;
                result.path = path;
                result.standard_match = standard_match;
                result.exact_model_match = exact_model_match;
                result.index_speaker_id = indexed_speaker;
            }
        }
    }
    return result;
}

std::vector<std::filesystem::path> default_index_roots(const std::filesystem::path& rvc_root,
                                                       const std::filesystem::path& model_path) {
    std::vector<fs::path> roots;
    const auto push = [&roots](const fs::path& candidate) {
        if (candidate.empty()) {
            return;
        }
        const fs::path normalized = candidate.lexically_normal();
        for (const auto& existing : roots) {
            if (existing.lexically_normal() == normalized) {
                return;
            }
        }
        roots.push_back(candidate);
    };
    if (!rvc_root.empty()) {
        push(rvc_root / "assets" / "indices");   // 官方 outside_index_root
        push(rvc_root / "logs");                 // 官方 index_root
    }
    push(model_path.parent_path());              // C++ 便利回退（社区包索引与模型同目录）
    return roots;
}

}  // namespace rvc::index
