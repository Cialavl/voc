module;
#include <cctype>
#include <cstdint>

module rvc.train;
import std;
import rvc.core;

extern "C++" {
namespace rvc::train {
// ============================================================================
// 多说话人清单（官方 tools/multispeaker.py 的 C++ 等价实现）
// ============================================================================

namespace {
std::string to_utf8(const std::filesystem::path& path) {
    const auto text = path.u8string();
    return std::string(reinterpret_cast<const char*>(text.data()), text.size());
}


constexpr std::array<std::string_view, 10> kAudioExtensions{
    ".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus", ".aac", ".wma", ".mp4", ".mkv"};

std::string lower_ascii(std::string text) {
    for (char& value : text) {
        value = static_cast<char>(std::tolower(static_cast<unsigned char>(value)));
    }
    return text;
}

bool is_multispeaker_audio(const std::filesystem::path& path) {
    const auto extension = lower_ascii(to_utf8(path.extension()));
    return std::ranges::find(kAudioExtensions, std::string_view{extension}) != kAudioExtensions.end();
}

/// SHA-1 → 40 位小写十六进制（官方 multispeaker.py 用 hashlib.sha1(path).hexdigest()[:10]）。
std::string sha1_hex(std::string_view data) {
    std::uint32_t hash[5] = {0x67452301U, 0xEFCDAB89U, 0x98BADCFEU, 0x10325476U, 0xC3D2E1F0U};
    std::vector<std::uint8_t> message(data.begin(), data.end());
    const auto bit_length = static_cast<std::uint64_t>(message.size()) * 8U;
    message.push_back(0x80U);
    while (message.size() % 64U != 56U) {
        message.push_back(0U);
    }
    for (int shift = 7; shift >= 0; --shift) {
        message.push_back(static_cast<std::uint8_t>((bit_length >> (shift * 8)) & 0xFFU));
    }
    const auto rotate_left = [](std::uint32_t value, int count) {
        return (value << count) | (value >> (32 - count));
    };
    for (size_t chunk = 0; chunk < message.size(); chunk += 64U) {
        std::uint32_t words[80]{};
        for (int index = 0; index < 16; ++index) {
            const size_t base = chunk + static_cast<size_t>(index) * 4U;
            words[index] = (static_cast<std::uint32_t>(message[base]) << 24U) |
                           (static_cast<std::uint32_t>(message[base + 1]) << 16U) |
                           (static_cast<std::uint32_t>(message[base + 2]) << 8U) |
                           static_cast<std::uint32_t>(message[base + 3]);
        }
        for (int index = 16; index < 80; ++index) {
            words[index] = rotate_left(words[index - 3] ^ words[index - 8] ^
                                           words[index - 14] ^ words[index - 16],
                                       1);
        }
        std::uint32_t a = hash[0];
        std::uint32_t b = hash[1];
        std::uint32_t c = hash[2];
        std::uint32_t d = hash[3];
        std::uint32_t e = hash[4];
        for (int index = 0; index < 80; ++index) {
            std::uint32_t f = 0U;
            std::uint32_t k = 0U;
            if (index < 20) {
                f = (b & c) | ((~b) & d);
                k = 0x5A827999U;
            } else if (index < 40) {
                f = b ^ c ^ d;
                k = 0x6ED9EBA1U;
            } else if (index < 60) {
                f = (b & c) | (b & d) | (c & d);
                k = 0x8F1BBCDCU;
            } else {
                f = b ^ c ^ d;
                k = 0xCA62C1D6U;
            }
            const std::uint32_t temp = rotate_left(a, 5) + f + e + k + words[index];
            e = d;
            d = c;
            c = rotate_left(b, 30);
            b = a;
            a = temp;
        }
        hash[0] += a;
        hash[1] += b;
        hash[2] += c;
        hash[3] += d;
        hash[4] += e;
    }
    char buffer[41]{};
    std::snprintf(buffer, sizeof(buffer), "%08x%08x%08x%08x%08x", hash[0], hash[1], hash[2],
                  hash[3], hash[4]);
    return std::string{buffer};
}

/// 官方 os.path.normcase(os.path.abspath(path)) 的 Windows 等价（小写 + 反斜杠）。
std::string normalized_absolute_path(const std::filesystem::path& path) {
    std::error_code error;
    auto absolute = std::filesystem::absolute(path, error);
    if (error) {
        absolute = path;
    }
    absolute = absolute.lexically_normal();
    std::string text = to_utf8(absolute);
    for (char& value : text) {
        if (value == '/') {
            value = '\\';
        }
        value = static_cast<char>(std::tolower(static_cast<unsigned char>(value)));
    }
    return text;
}

bool parse_digits(std::string_view text, int64_t* value) {
    // 11 位以内足够表示 0~109 / 任意合理重复次数；超长直接判非法，避免溢出。
    if (text.empty() || text.size() > 11) {
        return false;
    }
    int64_t result = 0;
    for (const char character : text) {
        if (character < '0' || character > '9') {
            return false;
        }
        result = result * 10 + (character - '0');
    }
    *value = result;
    return true;
}

/// 官方 SPEAKER_DIR_RE = ^(.+)_(\d+)_(\d+)$ 的等价解析（从右侧切两个 '_'）。
bool parse_speaker_dir_name(const std::string& name, std::string* speaker_name, int64_t* speaker_id,
                            int64_t* repeat) {
    const auto last = name.rfind('_');
    if (last == std::string::npos || last == 0) {
        return false;
    }
    const auto previous = name.rfind('_', last - 1);
    if (previous == std::string::npos || previous == 0) {
        return false;
    }
    std::string parsed_name = name.substr(0, previous);
    int64_t parsed_id = 0;
    int64_t parsed_repeat = 0;
    if (!parse_digits(std::string_view{name}.substr(previous + 1, last - previous - 1),
                      &parsed_id) ||
        !parse_digits(std::string_view{name}.substr(last + 1), &parsed_repeat)) {
        return false;
    }
    if (parsed_name.empty() || parsed_id < 0 || parsed_id > 109 || parsed_repeat < 1) {
        return false;
    }
    *speaker_name = std::move(parsed_name);
    *speaker_id = parsed_id;
    *repeat = parsed_repeat;
    return true;
}

std::string make_output_key(size_t index, int64_t speaker_id, const std::filesystem::path& path) {
    const std::string digest = sha1_hex(normalized_absolute_path(path)).substr(0, 10);
    return std::format("ms{:04d}_s{:03d}_{}", index, speaker_id, digest);
}

std::vector<std::filesystem::path> list_direct_child_dirs(const std::filesystem::path& root) {
    std::vector<std::filesystem::path> children;
    std::error_code error;
    for (std::filesystem::directory_iterator iterator(
             root, std::filesystem::directory_options::skip_permission_denied, error);
         iterator != std::filesystem::directory_iterator(); iterator.increment(error)) {
        if (error) {
            break;
        }
        std::error_code entry_error;
        if (iterator->is_directory(entry_error) && !entry_error) {
            children.push_back(iterator->path());
        }
    }
    std::sort(children.begin(), children.end(), [](const auto& left, const auto& right) {
        return to_utf8(left.filename()) < to_utf8(right.filename());
    });
    return children;
}

std::vector<std::filesystem::path> list_audio_files_recursive(const std::filesystem::path& root,
                                                              std::stop_token stop = {}) {
    std::vector<std::filesystem::path> files;
    std::error_code error;
    for (std::filesystem::recursive_directory_iterator iterator(
             root, std::filesystem::directory_options::skip_permission_denied, error);
         iterator != std::filesystem::recursive_directory_iterator(); iterator.increment(error)) {
        if (error) {
            break;
        }
        if (stop.stop_requested()) return {};
        std::error_code entry_error;
        if (iterator->is_regular_file(entry_error) && !entry_error &&
            is_multispeaker_audio(iterator->path())) {
            files.push_back(iterator->path());
        }
    }
    std::sort(files.begin(), files.end(), [](const auto& left, const auto& right) {
        const auto left_parent = left.parent_path();
        const auto right_parent = right.parent_path();
        if (left_parent != right_parent) return left_parent < right_parent;
        return to_utf8(left.filename()) < to_utf8(right.filename());
    });
    return files;
}

std::string trimmed_row_field(const std::string& field) {
    constexpr auto whitespace = " \t\r\n\f\v";
    const auto first = field.find_first_not_of(whitespace);
    return first == std::string::npos ? std::string{} : field.substr(first, field.find_last_not_of(whitespace) - first + 1);
}

}  // namespace

std::expected<MultispeakerRowResult, std::string> build_multispeaker_rows(
    const std::vector<MultispeakerRow>& rows, std::stop_token stop) {
    try {
        MultispeakerRowResult result;
        std::map<int64_t, std::string> names_by_id;
        for (size_t i = 0; i < rows.size(); ++i) {
            if (stop.stop_requested()) return std::unexpected("已取消扫描多说话人训练集");
            auto row = rows[i];
            row.path = trimmed_row_field(row.path);
            row.speaker_name = trimmed_row_field(row.speaker_name);
            if (row.path.empty() && row.speaker_name.empty() && row.speaker_id == -1 && row.repeat == 0) continue;
            const auto name = names_by_id.find(row.speaker_id);
            if (row.path.empty() || !valid_speaker_name(row.speaker_name) ||
                row.speaker_id < 0 || row.speaker_id >= kOfficialSpkEmbedDim || row.repeat < 1 ||
                (name != names_by_id.end() && name->second != row.speaker_name)) {
                result.invalid_rows.push_back(i + 1);
                continue;
            }
            std::error_code error;
            const auto folder = std::filesystem::absolute(rvc::core::utf8_path(row.path), error).lexically_normal();
            const auto files = error ? std::vector<std::filesystem::path>{} : list_audio_files_recursive(folder, stop);
            if (stop.stop_requested()) return std::unexpected("已取消扫描多说话人训练集");
            if (files.empty()) {
                result.invalid_rows.push_back(i + 1);
                continue;
            }
            row.path = to_utf8(folder);
            names_by_id.emplace(row.speaker_id, row.speaker_name);
            for (const auto& file : files) {
                result.manifest.entries.push_back({to_utf8(file), row.speaker_id, row.repeat,
                    make_output_key(result.manifest.entries.size(), row.speaker_id, file)});
            }
            result.manifest.rows.push_back(std::move(row));
        }
        for (const auto& [id, name] : names_by_id) result.manifest.speakers.push_back({id, name});
        return result;
    } catch (const std::exception& exception) {
        return std::unexpected(std::string{"扫描多说话人训练行失败："} + exception.what());
    }
}

std::expected<MultispeakerManifest, std::string> scan_multispeaker_root(const std::string& root) {
    try {
        if (root.empty()) {
            return std::unexpected("多说话人训练集总文件夹为空");
        }
        const auto root_path = rvc::core::utf8_path(root);
        std::error_code error;
        if (!std::filesystem::is_directory(root_path, error)) {
            return std::unexpected("多说话人训练集总文件夹不存在：" + root);
        }
        const auto child_dirs = list_direct_child_dirs(root_path);
        if (child_dirs.empty()) {
            return std::unexpected("多说话人训练集总文件夹中没有直接子文件夹");
        }
        MultispeakerManifest manifest;
        manifest.root = to_utf8(std::filesystem::absolute(root_path, error).lexically_normal());
        std::map<int64_t, std::string> names_by_id;
        std::vector<std::string> invalid;
        for (const auto& child : child_dirs) {
            const std::string child_name = to_utf8(child.filename());
            std::string speaker_name;
            int64_t speaker_id = 0;
            int64_t repeat = 0;
            const bool parsed =
                parse_speaker_dir_name(child_name, &speaker_name, &speaker_id, &repeat);
            const auto files = list_audio_files_recursive(child);
            const bool invalid_name = !parsed || !valid_speaker_name(speaker_name);
            const bool inconsistent = names_by_id.contains(speaker_id) &&
                                      names_by_id[speaker_id] != speaker_name;
            if (invalid_name || inconsistent || files.empty()) {
                invalid.push_back(child_name);
                continue;
            }
            names_by_id[speaker_id] = speaker_name;
            for (const auto& file : files) {
                MultispeakerEntry entry;
                entry.path = to_utf8(file);
                entry.speaker_id = speaker_id;
                entry.repeat = repeat;
                entry.output_key = make_output_key(manifest.entries.size(), speaker_id, file);
                manifest.entries.push_back(std::move(entry));
            }
        }
        if (!invalid.empty()) {
            std::string joined;
            for (size_t index = 0; index < invalid.size(); ++index) {
                if (index != 0) {
                    joined += ", ";
                }
                joined += invalid[index];
            }
            return std::unexpected(
                "多说话人子文件夹无效（格式应为 名称_ID_重复次数、ID 为 0~109、重复次数为正整数、"
                "同一 ID 的名称需一致且目录需有音频）：" +
                joined);
        }
        if (manifest.entries.empty()) {
            return std::unexpected("多说话人训练集总文件夹中没有有效音频");
        }
        for (const auto& [id, name] : names_by_id) {
            manifest.speakers.push_back(SpeakerInfo{id, name});
        }
        return manifest;
    } catch (const std::exception& exception) {
        return std::unexpected(std::string{"扫描多说话人训练集失败："} + exception.what());
    }
}

} // namespace rvc::train
}
