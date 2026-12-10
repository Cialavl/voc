#include "lib/foundation/text/text_blocks.h"

#include "lib/foundation/text/text.h"

#include <cstddef>

namespace voc::vocsp {
namespace {

bool is_space_cp(std::uint32_t cp) {
    switch (cp) {
    case ' ': case '\t': case '\n': case '\r': case '\f': case '\v': case 0x3000:
        return true;
    default:
        return false;
    }
}

// 弯引号、“”、『』、［］：入库前统一成空格
bool is_quote_cp(std::uint32_t cp) {
    switch (cp) {
    case 0x2018: case 0x2019: case 0x201C: case 0x201D: case 0x201E: case 0x201B:
    case 0x300A: case 0x300B:             // 《》
    case 0xFF08: case 0xFF09:             // （）
    case 0x3010: case 0x3011:             // 【】
    case 0x300E: case 0x300F:             // 『』
        return true;
    default:
        return false;
    }
}

bool is_dropped_for_match(std::uint32_t cp) {
    if (is_space_cp(cp)) return true;
    if (cp < 0x80) {
        switch (cp) {
        case ',': case '.': case '!': case '?': case ';': case ':':
            return true;
        default:
            return false;
        }
    }
    // CJK 标点 / 全角形式 / 通用标点区间
    if (cp >= 0x3000 && cp <= 0x303F) return true;
    if (cp >= 0xFF00 && cp <= 0xFFEF) return true;
    if (cp >= 0x2000 && cp <= 0x206F) return true;
    return false;
}

void append_utf8(std::string& out, std::uint32_t cp) {
    if (cp < 0x80) {
        out += static_cast<char>(cp);
    } else if (cp < 0x800) {
        out += static_cast<char>(0xC0 | (cp >> 6));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        out += static_cast<char>(0xE0 | (cp >> 12));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
        out += static_cast<char>(0xF0 | (cp >> 18));
        out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    }
}

} // namespace

std::vector<std::string> split_blocks(std::string_view text) {
    std::vector<std::string> blocks;
    std::string current;
    std::size_t start = 0;
    while (start <= text.size()) {
        std::size_t end = text.find('\n', start);
        const bool last = end == std::string_view::npos;
        if (last) end = text.size();
        std::string_view line = text.substr(start, end - start);
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);

        bool blank = line.empty();
        if (!blank) {
            blank = true;
            for (std::size_t i = 0; i < line.size();) {
                if (!is_space_cp(voc::utf8_next(line, i))) { blank = false; break; }
            }
        }
        if (blank && !current.empty()) {
            blocks.push_back(voc::trim_copy(current));
            current.clear();
        } else if (!blank) {
            if (!current.empty()) current += '\n';
            current += line;
        }
        if (last) break;
        start = end + 1;
    }
    if (!current.empty()) {
        const auto trimmed = voc::trim_copy(current);
        if (!trimmed.empty()) blocks.push_back(trimmed);
    }
    std::erase_if(blocks, [](const std::string& b) { return b.empty(); });
    return blocks;
}

std::string normalize_text(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    bool pending_space = false;   // 空白/引号先挂起，遇到下一个实字才落地，避免重复空格
    for (std::size_t i = 0; i < text.size();) {
        std::uint32_t cp = voc::utf8_next(text, i);
        if (cp >= 'A' && cp <= 'Z') cp = cp - 'A' + 'a';
        if (is_space_cp(cp) || is_quote_cp(cp) || (cp < 0x80 && cp == '"')) {
            pending_space = true;
            continue;
        }
        if (pending_space && !out.empty()) out += ' ';
        pending_space = false;
        append_utf8(out, cp);
    }
    return voc::trim_copy(out);
}

std::string clean_for_match(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    for (std::size_t i = 0; i < text.size();) {
        const std::uint32_t cp = voc::utf8_next(text, i);
        if (is_dropped_for_match(cp)) continue;
        append_utf8(out, cp);
    }
    return out;
}

std::int64_t count_chars(std::string_view text) {
    return static_cast<std::int64_t>(voc::utf8_count(clean_for_match(text)));
}

} // namespace voc::vocsp
