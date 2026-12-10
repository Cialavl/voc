// 官方 train/train_index.py 的 faiss 索引命名（added_*/trained_*.index）。
//
// 命名规则（train_index.py）：
//   trained: trained_IVF{n}_Flat_nprobe_{p}_{exp}_{v1|v2}[_spkid{id}].index
//   added:   added_IVF{n}_Flat_nprobe_{p}_{exp}_{v1|v2}[_spkid{id}].index
//
// 解析从右侧开始：先剥掉可选的 _spkid<N>，再把最后一个下划线右边当版本
// （v1/v2），左边整体就是 experiment（官方 experiment_name 来自模型名，
// 可能含下划线）。关键字比较全部大小写不敏感，对齐官方 re.IGNORECASE。

#include "rvc/index/index_naming.hpp"

#include <cctype>
#include <charconv>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

namespace rvc::index {
namespace {

constexpr std::string_view kIndexExtension = ".index";
constexpr std::string_view kTrainedPrefix = "trained_IVF";
constexpr std::string_view kAddedPrefix = "added_IVF";
constexpr std::string_view kFlatNprobeMarker = "_Flat_nprobe_";
constexpr std::string_view kSpeakerIdMarker = "spkid";

char ascii_lower(char value) {
    if (value >= 'A' && value <= 'Z') {
        return static_cast<char>(value - 'A' + 'a');
    }
    return value;
}

bool equals_ignore_case(std::string_view lhs, std::string_view rhs) {
    if (lhs.size() != rhs.size()) {
        return false;
    }
    for (std::size_t index = 0; index < lhs.size(); ++index) {
        if (ascii_lower(lhs[index]) != ascii_lower(rhs[index])) {
            return false;
        }
    }
    return true;
}

bool starts_with_ignore_case(std::string_view text, std::string_view prefix) {
    return text.size() >= prefix.size() &&
           equals_ignore_case(text.substr(0, prefix.size()), prefix);
}

bool ends_with_ignore_case(std::string_view text, std::string_view suffix) {
    return text.size() >= suffix.size() &&
           equals_ignore_case(text.substr(text.size() - suffix.size()), suffix);
}

/// 去掉目录部分，只留文件名（官方调用方传的就是 basename，这里只是宽容一点）。
std::string_view file_name_of(std::string_view path) {
    const std::size_t separator = path.find_last_of("/\\");
    if (separator == std::string_view::npos) {
        return path;
    }
    return path.substr(separator + 1);
}

/// 从 text 开头解析十进制非负整数；成功时 consumed 为消耗的字节数。
std::optional<int64_t> parse_decimal(std::string_view text, std::size_t& consumed) {
    consumed = 0;
    if (text.empty()) {
        return std::nullopt;
    }
    // 文件名里不接受符号（from_chars 会接受 '+'/'-'，这里先挡掉）。
    if (text.front() < '0' || text.front() > '9') {
        return std::nullopt;
    }
    int64_t value = 0;
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    if (result.ec != std::errc{} || result.ptr == text.data()) {
        return std::nullopt;
    }
    consumed = static_cast<std::size_t>(result.ptr - text.data());
    return value;
}

/// rest 末尾若是 _spkid<N> 就解析并返回 {speaker_id, 剩下的前缀}。
struct SpeakerSuffix {
    int64_t speaker_id = 0;
    std::string_view remainder;
};

std::optional<SpeakerSuffix> parse_speaker_suffix(std::string_view rest) {
    const std::size_t separator = rest.find_last_of('_');
    if (separator == std::string_view::npos) {
        return std::nullopt;
    }
    const std::string_view tail = rest.substr(separator + 1);
    if (!starts_with_ignore_case(tail, kSpeakerIdMarker)) {
        return std::nullopt;
    }
    const std::string_view digits = tail.substr(kSpeakerIdMarker.size());
    std::size_t consumed = 0;
    const auto speaker_id = parse_decimal(digits, consumed);
    if (!speaker_id.has_value() || consumed != digits.size()) {
        return std::nullopt;
    }
    return SpeakerSuffix{speaker_id.value(), rest.substr(0, separator)};
}

}  // namespace

std::string make_ivf_index_name(const IvfIndexNameParts& parts) {
    std::string name = parts.trained ? "trained_IVF" : "added_IVF";
    name += std::to_string(parts.nlist);
    name += "_Flat_nprobe_";
    name += std::to_string(parts.nprobe);
    if (!parts.experiment.empty()) {
        name += '_';
        name += parts.experiment;
    }
    if (!parts.version.empty()) {
        name += '_';
        name += parts.version;
    }
    if (parts.speaker_id.has_value()) {
        name += "_spkid";
        name += std::to_string(*parts.speaker_id);
    }
    name += kIndexExtension;
    return name;
}

std::optional<IvfIndexNameParts> parse_ivf_index_name(std::string_view file_name) {
    std::string_view stem = file_name_of(file_name);
    if (!ends_with_ignore_case(stem, kIndexExtension)) {
        return std::nullopt;
    }
    stem.remove_suffix(kIndexExtension.size());

    IvfIndexNameParts parts;
    std::string_view rest;
    if (starts_with_ignore_case(stem, kTrainedPrefix)) {
        parts.trained = true;
        rest = stem.substr(kTrainedPrefix.size());
    } else if (starts_with_ignore_case(stem, kAddedPrefix)) {
        parts.trained = false;
        rest = stem.substr(kAddedPrefix.size());
    } else {
        return std::nullopt;
    }

    std::size_t consumed = 0;
    const auto nlist = parse_decimal(rest, consumed);
    if (!nlist.has_value()) {
        return std::nullopt;
    }
    rest.remove_prefix(consumed);
    if (!starts_with_ignore_case(rest, kFlatNprobeMarker)) {
        return std::nullopt;
    }
    rest.remove_prefix(kFlatNprobeMarker.size());
    const auto nprobe = parse_decimal(rest, consumed);
    if (!nprobe.has_value()) {
        return std::nullopt;
    }
    rest.remove_prefix(consumed);
    if (rest.empty() || rest.front() != '_') {
        return std::nullopt;
    }
    rest.remove_prefix(1);
    if (rest.empty()) {
        return std::nullopt;
    }

    // ---- 从右侧解析：[_spkid<N>] → version → experiment ----
    std::optional<int64_t> speaker_id;
    if (const auto suffix = parse_speaker_suffix(rest); suffix.has_value()) {
        speaker_id = suffix->speaker_id;
        rest = suffix->remainder;
    }
    const std::size_t version_separator = rest.find_last_of('_');
    if (version_separator == std::string_view::npos) {
        return std::nullopt;
    }
    const std::string_view experiment = rest.substr(0, version_separator);
    const std::string_view version = rest.substr(version_separator + 1);
    if (experiment.empty()) {
        return std::nullopt;
    }
    std::string normalized_version;
    if (equals_ignore_case(version, "v1")) {
        normalized_version = "v1";
    } else if (equals_ignore_case(version, "v2")) {
        normalized_version = "v2";
    } else {
        return std::nullopt;
    }
    if (*nlist < 1 || *nprobe < 1) {
        return std::nullopt;  // 官方名字里 nlist / nprobe 都是正整数
    }

    parts.nlist = *nlist;
    parts.nprobe = *nprobe;
    parts.experiment = std::string(experiment);
    parts.version = std::move(normalized_version);
    parts.speaker_id = speaker_id;
    return parts;
}

bool matches_index_for_experiment(std::string_view file_name,
                                  std::string_view experiment,
                                  std::string_view version) {
    const auto parts = parse_ivf_index_name(file_name);
    if (!parts.has_value()) {
        return false;
    }
    return equals_ignore_case(parts->experiment, experiment) &&
           equals_ignore_case(parts->version, version);
}

}  // namespace rvc::index
