module;

module gsv.frontend;
import std;
import gsv.frontend.en;

extern "C++" {
namespace gsv::frontend::en {
namespace {

bool is_py_whitespace_cp(char32_t cp) noexcept {
    switch (cp) {
        case U' ':
        case U'\t':
        case U'\n':
        case U'\r':
        case U'\f':
        case U'\v':
        case 0x1C:
        case 0x1D:
        case 0x1E:
        case 0x1F:
        case 0x85:
        case 0xA0:
        case 0x1680:
        case 0x2028:
        case 0x2029:
        case 0x202F:
        case 0x205F:
        case 0x3000:
            return true;
        default:
            return cp >= 0x2000 && cp <= 0x200A;
    }
}

}  // namespace

bool py_is_space(char32_t cp) noexcept { return is_py_whitespace_cp(cp); }

bool py_is_word(char32_t cp) noexcept {
    if (cp < 0x80) {
        return is_ascii_alnum(cp) || cp == U'_';
    }
    // Python re 的 w = [a-zA-Z0-9_] + Unicode 字母/数字（str.isalnum）。
    // 共享的 utf8::is_word_codepoint 是"够用近似"，会把 £/°/™ 等符号误判成 word，
    // 导致 \b 相关规则（时间/单位/负号/序数）在符号紧邻时与 Python 不一致；
    // 这里对常见符号区做更精确的排除（英文 normalize 可达域内的关键字符是 Latin-1）。
    if (cp <= 0xFF) {
        if (cp >= 0xC0) {
            return cp != 0xD7 && cp != 0xF7;  // × ÷ 两个数学符号；其余 Latin-1 字母
        }
        switch (cp) {  // ª º 上标/分数/µ 等 isalnum==True 的 Latin-1 字符
            case 0xAA:
            case 0xB2:
            case 0xB3:
            case 0xB5:
            case 0xB9:
            case 0xBA:
            case 0xBC:
            case 0xBD:
            case 0xBE:
                return true;
            default:
                return false;
        }
    }
    if (cp >= 0x2000 && cp <= 0x218F) {  // General Punctuation / 上标 / 货币 / 字母符号 / Number Forms
        return false;
    }
    if (cp >= 0x2C00 && cp <= 0x2E7F) {  // 符号/箭头补充 / 补充标点
        return false;
    }
    if ((cp >= 0xFE00 && cp <= 0xFE0F) || (cp >= 0x1D000 && cp <= 0x1D7FF)) {
        return false;
    }
    return gsv::utf8::is_word_codepoint(cp);
}

std::string lower_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (std::size_t pos = 0; pos < s.size();) {
        const gsv::utf8::Decoded d = gsv::utf8::decode_at(s, pos);
        gsv::utf8::append_codepoint(out, ascii_lower(d.cp));
        pos += d.bytes;
    }
    return out;
}

bool istitle_ascii(std::string_view s) {
    if (s.empty()) {
        return false;
    }
    bool prev_cased = false;
    bool any_cased = false;
    for (std::size_t pos = 0; pos < s.size();) {
        const gsv::utf8::Decoded d = gsv::utf8::decode_at(s, pos);
        pos += d.bytes;
        if (is_ascii_upper(d.cp)) {
            if (prev_cased) {
                return false;
            }
            prev_cased = true;
            any_cased = true;
        } else if (is_ascii_lower(d.cp)) {
            if (!prev_cased) {
                return false;
            }
            prev_cased = true;
            any_cased = true;
        } else {
            prev_cased = false;
        }
    }
    return any_cased;
}

bool starts_with(std::string_view s, std::string_view prefix) noexcept {
    return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

bool ends_with(std::string_view s, std::string_view suffix) noexcept {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::string cps_slice(const Cps& cps, std::size_t begin, std::size_t end) {
    if (begin >= end || begin >= cps.size()) {
        return {};
    }
    end = std::min(end, cps.size());
    return gsv::utf8::from_codepoints(Cps(cps.begin() + static_cast<std::ptrdiff_t>(begin),
                                          cps.begin() + static_cast<std::ptrdiff_t>(end)));
}

void append_cps(Cps* out, const Cps& extra) { out->insert(out->end(), extra.begin(), extra.end()); }

void append_ascii(Cps* out, std::string_view ascii) {
    for (const char c : ascii) {
        out->push_back(static_cast<char32_t>(static_cast<unsigned char>(c)));
    }
}

std::string py_strip(std::string_view s) {
    const Cps cps = to_cps(s);
    std::size_t begin = 0;
    std::size_t end = cps.size();
    while (begin < end && py_is_space(cps[begin])) {
        ++begin;
    }
    while (end > begin && py_is_space(cps[end - 1])) {
        --end;
    }
    return gsv::utf8::from_codepoints(Cps(cps.begin() + static_cast<std::ptrdiff_t>(begin),
                                          cps.begin() + static_cast<std::ptrdiff_t>(end)));
}

std::vector<std::string> py_split(std::string_view s, std::string_view sep, int maxsplit) {
    std::vector<std::string> out;
    if (sep.empty()) {
        return {std::string(s)};
    }
    std::size_t pos = 0;
    int done = 0;
    while (maxsplit < 0 || done < maxsplit) {
        const std::size_t at = s.find(sep, pos);
        if (at == std::string_view::npos) {
            break;
        }
        out.emplace_back(s.substr(pos, at - pos));
        pos = at + sep.size();
        ++done;
    }
    out.emplace_back(s.substr(pos));
    return out;
}

std::string py_join(const std::vector<std::string>& parts, std::string_view sep) {
    std::string out;
    for (std::size_t i = 0; i < parts.size(); ++i) {
        if (i != 0) {
            out.append(sep);
        }
        out.append(parts[i]);
    }
    return out;
}

std::string collapse_whitespace(std::string_view s) {
    const Cps cps = to_cps(s);
    Cps out;
    out.reserve(cps.size());
    bool in_ws = false;
    for (const char32_t cp : cps) {
        if (py_is_space(cp)) {
            if (!in_ws) {
                out.push_back(U' ');
            }
            in_ws = true;
        } else {
            in_ws = false;
            out.push_back(cp);
        }
    }
    return from_cps(out);
}

}  // namespace gsv::frontend::en
} // extern "C++"
