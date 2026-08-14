module;
#include <windows.h>
export module text_utils;
import std.compat;
import encoding;

export constexpr double kZhRate = 0.21;

export bool is_space(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

export std::string strip(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && is_space(s[a])) a++;
    while (b > a && is_space(s[b - 1])) b--;
    return s.substr(a, b - a);
}

export std::string read_text_file(const std::string& path) {
    return voc_enc::Codec::read_file_auto(path);
}

export std::string normalize_text(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    for (size_t i = 0; i < in.size();) {
        unsigned char c = in[i];
        if (c == 0xE2 && i + 2 < in.size() && (unsigned char)in[i + 1] == 0x80) {
            unsigned char q = in[i + 2];
            if (q == 0x98 || q == 0x99 || q == 0x9C || q == 0x9D) { out += ' '; i += 3; continue; }
            if (q == 0x8A || q == 0x8B) { i += 3; out += ' '; continue; }
        }
        if (c == 0xEF && i + 2 < in.size() && (unsigned char)in[i + 1] == 0xBC) {
            if ((unsigned char)in[i + 2] == 0x88 || (unsigned char)in[i + 2] == 0x89) { i += 3; out += ' '; continue; }
        }
        if (c == 0xE3 && i + 2 < in.size() && (unsigned char)in[i + 1] == 0x80) {
            if ((unsigned char)in[i + 2] == 0x90 || (unsigned char)in[i + 2] == 0x91) { i += 3; out += ' '; continue; }
        }
        if (c == '"') { out += ' '; i++; continue; }
        if (is_space((char)c)) {
            out += ' '; i++;
            while (i < in.size() && is_space(in[i])) i++;
            continue;
        }
        if (c < 0x80 && c >= 'A' && c <= 'Z') c += 32;
        out += (char)c; i++;
    }
    return out;
}

export uint32_t next_cp(const std::string& s, size_t& i) {
    unsigned char c = s[i];
    if (c < 0x80) { i++; return c; }
    if ((c & 0xE0) == 0xC0) { auto cp = (c & 0x1F); cp = (cp << 6) | ((unsigned char)s[i + 1] & 0x3F); i += 2; return cp; }
    if ((c & 0xF0) == 0xE0) { auto cp = (c & 0x0F); cp = (cp << 6) | ((unsigned char)s[i + 1] & 0x3F); cp = (cp << 6) | ((unsigned char)s[i + 2] & 0x3F); i += 3; return cp; }
    auto cp = (c & 0x07); cp = (cp << 6) | ((unsigned char)s[i + 1] & 0x3F); cp = (cp << 6) | ((unsigned char)s[i + 2] & 0x3F); cp = (cp << 6) | ((unsigned char)s[i + 3] & 0x3F); i += 4; return cp;
}

export int64_t count_utf8_chars(const std::string& s) {
    int64_t n = 0;
    size_t i = 0;
    while (i < s.size()) { next_cp(s, i); n++; }
    return n;
}

export double approx_dur(const std::string& text, double max_dur) {
    int64_t zh = 0, en = 0, other = 0;
    size_t i = 0;
    while (i < text.size()) {
        uint32_t cp = next_cp(text, i);
        if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v') continue;
        if (cp >= 0x4E00 && cp <= 0x9FFF) zh++;
        else if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) en++;
        else other++;
    }
    if (zh > en) zh += other; else en += other;
    double d = zh * kZhRate + en * 0.082;
    return d < max_dur ? d : max_dur;
}
