module;

module gsv.frontend;
import std;
import gsv.frontend.utf8;

extern "C++" {
namespace gsv::utf8 {
namespace {

// 把首字节 + 后续字节合成码点；失败返回 U+FFFD 且 bytes=1。
Decoded decode_impl(unsigned char b0, std::string_view s, std::size_t pos) noexcept {
    const std::size_t n = s.size();
    if (b0 < 0x80) {
        return {static_cast<char32_t>(b0), 1};
    }
    int need = 0;
    char32_t cp = 0;
    if ((b0 & 0xE0) == 0xC0) {
        need = 1;
        cp = b0 & 0x1F;
    } else if ((b0 & 0xF0) == 0xE0) {
        need = 2;
        cp = b0 & 0x0F;
    } else if ((b0 & 0xF8) == 0xF0) {
        need = 3;
        cp = b0 & 0x07;
    } else {
        return {0xFFFD, 1};
    }
    if (pos + static_cast<std::size_t>(need) >= n + 0 && pos + static_cast<std::size_t>(need) > n - 1) {
        // 剩余字节不足
        if (pos + static_cast<std::size_t>(need) >= n) {
            return {0xFFFD, 1};
        }
    }
    for (int i = 1; i <= need; ++i) {
        const unsigned char b = static_cast<unsigned char>(s[pos + static_cast<std::size_t>(i)]);
        if ((b & 0xC0) != 0x80) {
            return {0xFFFD, 1};
        }
        cp = (cp << 6) | (b & 0x3F);
    }
    return {cp, static_cast<std::size_t>(need + 1)};
}

}  // namespace

Decoded decode_at(std::string_view s, std::size_t pos) noexcept {
    if (pos >= s.size()) {
        return {0xFFFD, 1};
    }
    return decode_impl(static_cast<unsigned char>(s[pos]), s, pos);
}

std::size_t length(std::string_view s) noexcept {
    std::size_t count = 0;
    for (std::size_t pos = 0; pos < s.size();) {
        const Decoded d = decode_at(s, pos);
        pos += d.bytes;
        ++count;
    }
    return count;
}

std::vector<char32_t> to_codepoints(std::string_view s) {
    std::vector<char32_t> out;
    out.reserve(s.size());
    for (std::size_t pos = 0; pos < s.size();) {
        const Decoded d = decode_at(s, pos);
        out.push_back(d.cp);
        pos += d.bytes;
    }
    return out;
}

void append_codepoint(std::string& out, char32_t cp) {
    if (cp <= 0x7F) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

std::string encode(char32_t cp) {
    std::string out;
    append_codepoint(out, cp);
    return out;
}

std::string from_codepoints(const std::vector<char32_t>& cps) {
    std::string out;
    out.reserve(cps.size());
    for (const char32_t cp : cps) {
        append_codepoint(out, cp);
    }
    return out;
}

char32_t at(std::string_view s, std::size_t index) {
    std::size_t pos = 0;
    std::size_t i = 0;
    while (pos < s.size()) {
        const Decoded d = decode_at(s, pos);
        if (i == index) {
            return d.cp;
        }
        pos += d.bytes;
        ++i;
    }
    return 0xFFFD;
}

std::string slice(std::string_view s, std::size_t begin, std::size_t end) {
    std::size_t pos = 0;
    std::size_t i = 0;
    std::size_t start_byte = s.size();
    while (pos < s.size()) {
        if (i == begin && start_byte == s.size()) {
            start_byte = pos;
        }
        if (i == end) {
            return std::string(s.substr(std::min(start_byte, s.size()), pos - std::min(start_byte, s.size())));
        }
        const Decoded d = decode_at(s, pos);
        pos += d.bytes;
        ++i;
    }
    if (start_byte == s.size()) {
        return {};
    }
    return std::string(s.substr(start_byte));
}

namespace {
std::vector<char32_t> set_of(std::string_view chars) { return to_codepoints(chars); }
}  // namespace

bool contains(std::string_view s, char32_t cp) noexcept {
    for (std::size_t pos = 0; pos < s.size();) {
        const Decoded d = decode_at(s, pos);
        if (d.cp == cp) {
            return true;
        }
        pos += d.bytes;
    }
    return false;
}

bool in_set(char32_t cp, const std::vector<char32_t>& set) noexcept {
    return std::find(set.begin(), set.end(), cp) != set.end();
}

bool all_in_set(std::string_view s, const std::vector<char32_t>& set) noexcept {
    if (s.empty()) {
        return true;
    }
    for (std::size_t pos = 0; pos < s.size();) {
        const Decoded d = decode_at(s, pos);
        if (!in_set(d.cp, set)) {
            return false;
        }
        pos += d.bytes;
    }
    return true;
}

std::string lstrip(std::string_view s, std::string_view strip_chars) {
    const auto chars = set_of(strip_chars);
    std::size_t pos = 0;
    while (pos < s.size()) {
        const Decoded d = decode_at(s, pos);
        if (!in_set(d.cp, chars)) {
            break;
        }
        pos += d.bytes;
    }
    return std::string(s.substr(pos));
}

std::string rstrip(std::string_view s, std::string_view strip_chars) {
    const auto chars = set_of(strip_chars);
    const auto cps = to_codepoints(s);
    std::size_t end = cps.size();
    while (end > 0 && in_set(cps[end - 1], chars)) {
        --end;
    }
    return from_codepoints(std::vector<char32_t>(cps.begin(), cps.begin() + static_cast<std::ptrdiff_t>(end)));
}

std::string strip(std::string_view s, std::string_view strip_chars) {
    return lstrip(rstrip(s, strip_chars), strip_chars);
}

bool is_word_codepoint(char32_t cp) noexcept {
    if (cp < 0x80) {
        return (cp >= U'0' && cp <= U'9') || (cp >= U'A' && cp <= U'Z') || (cp >= U'a' && cp <= U'z') ||
               cp == U'_';
    }
    // C1/C0 控制与常见标点/符号区：视为非 word
    if (cp >= 0x2000 && cp <= 0x206F) {  // General Punctuation
        return false;
    }
    if (cp >= 0x3000 && cp <= 0x303F) {  // CJK Symbols and Punctuation（含 。，、「」）
        return false;
    }
    if (cp >= 0xFF00 && cp <= 0xFF65) {  // 全角 ASCII / 半角片假名（含 ！？，）
        return false;
    }
    if (cp >= 0x2190 && cp <= 0x2BFF) {  // 箭头/数学/杂项符号
        return false;
    }
    if (cp >= 0x1F000 && cp <= 0x1FAFF) {  // emoji
        return false;
    }
    if (cp == 0x00A0 || cp == 0x3000 || cp == 0x2028 || cp == 0x2029) {
        return false;
    }
    return true;
}

}  // namespace gsv::utf8
} // extern "C++"
