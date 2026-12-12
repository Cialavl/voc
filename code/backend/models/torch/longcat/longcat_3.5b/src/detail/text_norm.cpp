module;

#include <cstddef>

module tvlib.runtime;
import std;
import tvlib.detail;

extern "C++" {
namespace tvlib::detail::text {
namespace {

constexpr double kZhSecondsPerChar = 0.21;   // 中文：约 0.21s / 字
constexpr double kEnSecondsPerChar = 0.082;  // 英文：约 0.082s / 字符

bool is_space(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

// "。。" 之类的多字节标点：统一判断前缀，命中就吞掉 3 字节输出一个空格
bool is_normalized_punct(std::string_view s, std::size_t i, std::size_t& width) {
    if (i + 2 >= s.size()) return false;
    const auto c0 = static_cast<unsigned char>(s[i]);
    const auto c1 = static_cast<unsigned char>(s[i + 1]);
    const auto c2 = static_cast<unsigned char>(s[i + 2]);
    if (c0 == 0xE2 && c1 == 0x80) {
        // ‘ ’ “ ” / ‚ ‹ → 空格；效果上都是引号类
        if (c2 == 0x98 || c2 == 0x99 || c2 == 0x9C || c2 == 0x9D || c2 == 0x8A || c2 == 0x8B) {
            width = 3;
            return true;
        }
    }
    if (c0 == 0xEF && c1 == 0xBC && (c2 == 0x88 || c2 == 0x89)) {   // ［］ 括号变体
        width = 3;
        return true;
    }
    if (c0 == 0xE3 && c1 == 0x80 && (c2 == 0x90 || c2 == 0x91)) {   // 『』
        width = 3;
        return true;
    }
    return false;
}

} // namespace

std::uint32_t next_code_point(std::string_view s, std::size_t& i) {
    const auto c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) { ++i; return c; }
    if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
        auto cp = static_cast<std::uint32_t>(c & 0x1F);
        cp = (cp << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3F);
        i += 2;
        return cp;
    }
    if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
        auto cp = static_cast<std::uint32_t>(c & 0x0F);
        cp = (cp << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3F);
        cp = (cp << 6) | (static_cast<unsigned char>(s[i + 2]) & 0x3F);
        i += 3;
        return cp;
    }
    if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
        auto cp = static_cast<std::uint32_t>(c & 0x07);
        cp = (cp << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3F);
        cp = (cp << 6) | (static_cast<unsigned char>(s[i + 2]) & 0x3F);
        cp = (cp << 6) | (static_cast<unsigned char>(s[i + 3]) & 0x3F);
        i += 4;
        return cp;
    }
    ++i;   // 非法序列：按单字节吞掉，避免死循环
    return 0xFFFD;
}

std::string normalize(std::string_view in) {
    std::string out;
    out.reserve(in.size());
    std::size_t width = 0;
    for (std::size_t i = 0; i < in.size();) {
        const auto c = static_cast<unsigned char>(in[i]);
        if (is_normalized_punct(in, i, width)) { out += ' '; i += width; continue; }
        if (c == '"') { out += ' '; ++i; continue; }
        // 换行保留为句界（长文本常按行写、单行内没有句号，压成空格会让整篇变成一句）；
        // 连续空白（含换行）压成一个 '\n'，切分器据此断句。
        if (c == '\n' || c == '\r') {
            out += '\n';
            ++i;
            while (i < in.size() && is_space(in[i])) ++i;
            continue;
        }
        if (is_space(static_cast<char>(c))) {
            out += ' ';
            ++i;
            while (i < in.size() && is_space(in[i]) && in[i] != '\n' && in[i] != '\r') ++i;
            continue;
        }
        if (c < 0x80 && c >= 'A' && c <= 'Z') {
            out += static_cast<char>(c - 'A' + 'a');
            ++i;
            continue;
        }
        out += static_cast<char>(c);
        ++i;
    }
    return out;
}

double approx_seconds(std::string_view text, double max_seconds) {
    std::int64_t zh = 0, en = 0, other = 0;
    for (std::size_t i = 0; i < text.size();) {
        const std::uint32_t cp = next_code_point(text, i);
        if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v') continue;
        if (cp >= 0x4E00 && cp <= 0x9FFF) ++zh;
        else if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) ++en;
        else ++other;
    }
    if (zh > en) zh += other; else en += other;
    const double seconds = static_cast<double>(zh) * kZhSecondsPerChar + static_cast<double>(en) * kEnSecondsPerChar;
    return std::min(seconds, max_seconds);
}

} // namespace tvlib::detail::text
} // extern "C++"
