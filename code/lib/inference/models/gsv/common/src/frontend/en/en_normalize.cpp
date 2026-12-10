#include "frontend/en/en_normalize.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "frontend/en/en_common.hpp"
#include "frontend/en/en_inflect.hpp"
#include "en_nfd_table.inc"

namespace gsv::frontend::en {
namespace {

using Cps = std::vector<char32_t>;

// ---------------------------------------------------------------------------
// 基础判定
// ---------------------------------------------------------------------------

bool is_digit_cp(char32_t c) noexcept { return c >= U'0' && c <= U'9'; }

// expend.RE_ASMD 里的上标集合 [⁰¹²³⁴⁵⁶⁷⁸⁹ˣʸⁿ]
bool is_superscript(char32_t c) noexcept {
    return c == 0x2070 || c == 0x00B9 || c == 0x00B2 || c == 0x00B3 || (c >= 0x2074 && c <= 0x2079) ||
           c == 0x02E3 || c == 0x02B8 || c == 0x207F;
}

bool is_asmd_op(char32_t c) noexcept { return c == U'+' || c == U'-' || c == 0x00D7 || c == 0x00F7 || c == U'='; }

// Python re 的 \b：位置 i 处（i==0 或 i==size 也合法）
bool at_word_boundary(const Cps& c, std::size_t i) noexcept {
    const bool left = i > 0 && py_is_word(c[i - 1]);
    const bool right = i < c.size() && py_is_word(c[i]);
    return left != right;
}

std::size_t scan_digits(const Cps& c, std::size_t i) noexcept {
    while (i < c.size() && is_digit_cp(c[i])) {
        ++i;
    }
    return i;
}

std::string digits_to_string(const Cps& c, std::size_t begin, std::size_t end) {
    std::string out;
    out.reserve(end - begin);
    for (std::size_t i = begin; i < end; ++i) {
        if (is_digit_cp(c[i])) {
            out.push_back(static_cast<char>(c[i]));
        }
    }
    return out;
}

std::string cps_to_utf8(const Cps& c, std::size_t begin, std::size_t end) {
    return gsv::utf8::from_codepoints(Cps(c.begin() + static_cast<std::ptrdiff_t>(begin),
                                          c.begin() + static_cast<std::ptrdiff_t>(end)));
}

std::string canonical_digits(std::string_view s) {
    std::size_t first = 0;
    while (first < s.size() && s[first] == '0') {
        ++first;
    }
    if (first == s.size()) {
        return "0";
    }
    return std::string(s.substr(first));
}

std::string replace_all(std::string s, std::string_view from, std::string_view to) {
    if (from.empty()) {
        return s;
    }
    std::string out;
    out.reserve(s.size());
    std::size_t pos = 0;
    while (true) {
        const std::size_t at = s.find(from, pos);
        if (at == std::string::npos) {
            out.append(s.substr(pos));
            break;
        }
        out.append(s.substr(pos, at - pos));
        out.append(to);
        pos = at + from.size();
    }
    return out;
}

bool parse_uint(std::string_view s, unsigned long long* out) {
    if (s.empty()) {
        return false;
    }
    unsigned long long value = 0;
    for (const char ch : s) {
        if (ch < '0' || ch > '9') {
            return false;
        }
        value = value * 10ULL + static_cast<unsigned long long>(ch - '0');
    }
    *out = value;
    return true;
}

// English 的 filter 允许字符集：[ A-Za-z'.,?!\-]
bool is_allowed_after_normalize(char32_t c) noexcept {
    return c == U' ' || is_ascii_alpha(c) || c == U'\'' || c == U'.' || c == U',' || c == U'?' || c == U'!' ||
           c == U'-';
}

// ---------------------------------------------------------------------------
// english.rep_map（注意：pattern 由 re.escape 生成，[;:：，；] 与 ["’] 是字面串）
// ---------------------------------------------------------------------------
std::string apply_rep_map_impl(const Cps& cps) {
    static const std::array<char32_t, 7> kLit1 = {U'[', U';', U':', 0xFF1A, 0xFF0C, 0xFF1B, U']'};
    static const std::array<char32_t, 4> kLit2 = {U'[', U'"', 0x2019, U']'};
    Cps out;
    out.reserve(cps.size());
    std::size_t i = 0;
    const std::size_t n = cps.size();
    while (i < n) {
        bool matched = false;
        if (i + kLit1.size() <= n) {
            bool same = true;
            for (std::size_t k = 0; k < kLit1.size(); ++k) {
                if (cps[i + k] != kLit1[k]) {
                    same = false;
                    break;
                }
            }
            if (same) {
                out.push_back(U',');
                i += kLit1.size();
                matched = true;
            }
        }
        if (!matched && i + kLit2.size() <= n) {
            bool same = true;
            for (std::size_t k = 0; k < kLit2.size(); ++k) {
                if (cps[i + k] != kLit2[k]) {
                    same = false;
                    break;
                }
            }
            if (same) {
                out.push_back(U'\'');
                i += kLit2.size();
                matched = true;
            }
        }
        if (matched) {
            continue;
        }
        if (cps[i] == 0x3002) {  // 。
            out.push_back(U'.');
        } else if (cps[i] == 0xFF01) {  // ！
            out.push_back(U'!');
        } else if (cps[i] == 0xFF1F) {  // ？
            out.push_back(U'?');
        } else {
            out.push_back(cps[i]);
        }
        ++i;
    }
    return gsv::utf8::from_codepoints(out);
}

// ---------------------------------------------------------------------------
// expend.normalize 的各条规则（按 Python 顺序执行）
// ---------------------------------------------------------------------------

// _ordinal_number_re = r"\b([0-9]+)\. " -> _convert_ordinal: ordinal(g1) + ", "
std::optional<Error> rule_ordinal_number(const Cps& in, Cps* out) {
    out->clear();
    const std::size_t n = in.size();
    std::size_t i = 0;
    while (i < n) {
        if (at_word_boundary(in, i) && is_digit_cp(in[i])) {
            const std::size_t j = scan_digits(in, i);
            if (j + 1 < n && in[j] == U'.' && in[j + 1] == U' ') {
                std::string ord;
                if (auto err = inflect_ordinal(digits_to_string(in, i, j), &ord); err.has_value()) {
                    return err;
                }
                append_ascii(out, ord);
                out->push_back(U',');
                out->push_back(U' ');
                i = j + 2;
                continue;
            }
        }
        out->push_back(in[i]);
        ++i;
    }
    return std::nullopt;
}

// RE_ASMD 的操作数（三个 alternation，按源码顺序）
bool match_operand(const Cps& c, std::size_t i, std::size_t* end) {
    const std::size_t n = c.size();
    {
        std::size_t j = i;
        if (j < n && c[j] == U'-') {
            ++j;
        }
        if (j < n && is_digit_cp(c[j])) {
            j = scan_digits(c, j);
            if (j < n && c[j] == U'.' && j + 1 < n && is_digit_cp(c[j + 1])) {
                j = scan_digits(c, j + 1);
            }
            while (j < n && is_superscript(c[j])) {
                ++j;
            }
            *end = j;
            return true;
        }
    }
    if (i < n && c[i] == U'.') {
        std::size_t j = i + 1;
        if (j < n && is_digit_cp(c[j])) {
            j = scan_digits(c, j);
            while (j < n && is_superscript(c[j])) {
                ++j;
            }
            *end = j;
            return true;
        }
    }
    if (i < n && is_ascii_alpha(c[i])) {
        std::size_t j = i + 1;
        while (j < n && is_superscript(c[j])) {
            ++j;
        }
        *end = j;
        return true;
    }
    return false;
}

// while RE_ASMD.search(text): text = RE_ASMD.sub(replace_asmd, text)
void apply_asmd_loop(const Cps& in, Cps* out) {
    static const std::unordered_map<char32_t, std::string_view> kMap = {
        {U'+', " plus "}, {U'-', " minus "}, {0x00D7, " times "}, {0x00F7, " divided by "}, {U'=', " Equals "}};
    Cps text = in;
    for (;;) {
        Cps next;
        next.reserve(text.size());
        bool changed = false;
        const std::size_t n = text.size();
        std::size_t i = 0;
        while (i < n) {
            std::size_t o1 = 0;
            if (match_operand(text, i, &o1)) {
                std::size_t p = o1;
                while (p < n && py_is_space(text[p])) {
                    ++p;
                }
                if (p > o1 && p < n && is_asmd_op(text[p])) {
                    const char32_t op = text[p];
                    std::size_t q = p + 1;
                    while (q < n && py_is_space(text[q])) {
                        ++q;
                    }
                    std::size_t o2 = 0;
                    if (q > p + 1 && match_operand(text, q, &o2)) {
                        for (std::size_t k = i; k < o1; ++k) {
                            next.push_back(text[k]);
                        }
                        append_ascii(&next, kMap.at(op));
                        for (std::size_t k = q; k < o2; ++k) {
                            next.push_back(text[k]);
                        }
                        i = o2;
                        changed = true;
                        continue;
                    }
                }
            }
            next.push_back(text[i]);
            ++i;
        }
        text = std::move(next);
        if (!changed) {
            break;
        }
    }
    *out = std::move(text);
}

// RE_INTEGER = r"(?:^|\s+)(-)(\d+)" -> "negative " + digits
std::optional<Error> rule_integer(const Cps& in, Cps* out) {
    out->clear();
    const std::size_t n = in.size();
    std::size_t i = 0;
    while (i < n) {
        const bool run_start =
            (i == 0) || (py_is_space(in[i]) && (i == 0 || !py_is_space(in[i - 1])));
        if (run_start) {
            std::size_t j = i;
            while (j < n && py_is_space(in[j])) {
                ++j;
            }
            if (j + 1 < n && in[j] == U'-' && is_digit_cp(in[j + 1])) {
                const std::size_t k = scan_digits(in, j + 1);
                append_ascii(out, "negative ");
                for (std::size_t t = j + 1; t < k; ++t) {
                    out->push_back(in[t]);
                }
                i = k;
                continue;
            }
        }
        out->push_back(in[i]);
        ++i;
    }
    return std::nullopt;
}

// _comma_number_re = r"([0-9][0-9\,]+[0-9])" -> 去掉逗号
std::optional<Error> rule_comma_number(const Cps& in, Cps* out) {
    out->clear();
    const std::size_t n = in.size();
    std::size_t i = 0;
    while (i < n) {
        if (is_digit_cp(in[i])) {
            std::size_t j = i + 1;
            while (j < n && (is_digit_cp(in[j]) || in[j] == U',')) {
                ++j;
            }
            std::size_t last = j;
            while (last > i && !is_digit_cp(in[last - 1])) {
                --last;
            }
            if (last - i >= 3) {
                for (std::size_t k = i; k < last; ++k) {
                    if (in[k] != U',') {
                        out->push_back(in[k]);
                    }
                }
                i = last;
                continue;
            }
        }
        out->push_back(in[i]);
        ++i;
    }
    return std::nullopt;
}

std::optional<Error> expand_time(int hour, int minute, std::string* out) {
    const std::string period = hour < 12 ? "a.m." : "p.m.";
    int h = hour;
    if (h > 12) {
        h -= 12;
    }
    std::string hour_word;
    if (auto err = inflect_number_to_words(std::to_string(h), 0, "and", "zero", &hour_word); err.has_value()) {
        return err;
    }
    if (minute == 0) {
        *out = hour_word + " o'clock " + period;
        return std::nullopt;
    }
    std::string minute_word;
    if (auto err = inflect_number_to_words(std::to_string(minute), 0, "and", "zero", &minute_word);
        err.has_value()) {
        return err;
    }
    *out = hour_word + " " + minute_word + " " + period;
    return std::nullopt;
}

// _time_re = r"\b([01]?[0-9]|2[0-3]):([0-5][0-9])\b"
std::optional<Error> rule_time(const Cps& in, Cps* out) {
    out->clear();
    const std::size_t n = in.size();
    std::size_t i = 0;
    while (i < n) {
        bool matched = false;
        if (at_word_boundary(in, i) && is_digit_cp(in[i])) {
            auto try_at = [&](std::size_t hpos, int hour, std::size_t* end) -> bool {
                if (hpos >= n || in[hpos] != U':') {
                    return false;
                }
                if (hpos + 2 >= n) {
                    return false;
                }
                if (!(in[hpos + 1] >= U'0' && in[hpos + 1] <= U'5') || !is_digit_cp(in[hpos + 2])) {
                    return false;
                }
                const std::size_t e = hpos + 3;
                if (!at_word_boundary(in, e)) {
                    return false;
                }
                *end = e;
                return true;
            };
            // alt1 [01]?[0-9]：先按 2 位（可选组存在）尝试，再按 1 位
            std::size_t end = 0;
            if ((in[i] == U'0' || in[i] == U'1') && i + 1 < n && is_digit_cp(in[i + 1])) {
                const int hour = (in[i] - U'0') * 10 + (in[i + 1] - U'0');
                if (try_at(i + 2, hour, &end)) {
                    std::string rep;
                    if (auto err = expand_time(hour, (in[i + 2 + 1] - U'0') * 10 + (in[i + 2 + 2] - U'0'), &rep);
                        err.has_value()) {
                        return err;
                    }
                    append_ascii(out, rep);
                    i = end;
                    matched = true;
                }
            }
            if (!matched) {
                const int hour = static_cast<int>(in[i] - U'0');
                if (try_at(i + 1, hour, &end)) {
                    const int minute = (in[i + 2] - U'0') * 10 + (in[i + 3] - U'0');
                    std::string rep;
                    if (auto err = expand_time(hour, minute, &rep); err.has_value()) {
                        return err;
                    }
                    append_ascii(out, rep);
                    i = end;
                    matched = true;
                }
            }
            if (!matched && in[i] == U'2' && i + 1 < n && in[i + 1] >= U'0' && in[i + 1] <= U'3') {
                const int hour = 20 + static_cast<int>(in[i + 1] - U'0');
                if (try_at(i + 2, hour, &end)) {
                    const int minute = (in[i + 3] - U'0') * 10 + (in[i + 4] - U'0');
                    std::string rep;
                    if (auto err = expand_time(hour, minute, &rep); err.has_value()) {
                        return err;
                    }
                    append_ascii(out, rep);
                    i = end;
                    matched = true;
                }
            }
        }
        if (!matched) {
            out->push_back(in[i]);
            ++i;
        }
    }
    return std::nullopt;
}

// ---------------- 计量单位 ----------------

struct UnitDef {
    Cps cps;
    std::string name;
};

const std::vector<UnitDef>& measurement_units() {
    static const std::vector<UnitDef> kUnits = [] {
        std::vector<UnitDef> units;
        const std::array<std::string_view, 12> names = {"m",   "km",  "km/h", "ft",   "L",    "tbsp",
                                                        "tsp", "h",   "min",  "s",    "\u00b0C", "\u00b0F"};
        for (const std::string_view name : names) {
            units.push_back(UnitDef{to_cps(name), std::string(name)});
        }
        return units;
    }();
    return kUnits;
}

struct MeasureWord {
    std::string_view singular;
    std::string_view plural;
};

const std::unordered_map<std::string, MeasureWord>& measurement_map() {
    static const std::unordered_map<std::string, MeasureWord> kMap = {
        {"m", {"meter", "meters"}},
        {"km", {"kilometer", "kilometers"}},
        {"km/h", {"kilometer per hour", "kilometers per hour"}},
        {"ft", {"feet", "feet"}},
        {"L", {"liter", "liters"}},
        {"tbsp", {"tablespoon", "tablespoons"}},
        {"tsp", {"teaspoon", "teaspoons"}},
        {"h", {"hour", "hours"}},
        {"min", {"minute", "minutes"}},
        {"s", {"second", "seconds"}},
        {"\u00b0C", {"degree celsius", "degrees celsius"}},
        {"\u00b0F", {"degree fahrenheit", "degrees fahrenheit"}},
    };
    return kMap;
}

std::string expand_measurement(const std::string& unit, const std::string& group1, bool has_decimal) {
    std::string without = replace_all(group1, unit, "");
    without = replace_all(without, ".", "");
    const bool is_one = canonical_digits(without) == "1";
    const int ptr = (has_decimal || !is_one) ? 1 : 0;
    const MeasureWord& words = measurement_map().at(unit);
    const std::string_view repl = ptr == 0 ? words.singular : words.plural;
    std::string to = " ";
    to.append(repl);
    return replace_all(group1, unit, to);
}

bool match_unit_at(const Cps& in, std::size_t pos, const UnitDef** unit, std::size_t* end) {
    const std::size_t n = in.size();
    for (const UnitDef& candidate : measurement_units()) {
        if (pos + candidate.cps.size() > n) {
            continue;
        }
        bool same = true;
        for (std::size_t k = 0; k < candidate.cps.size(); ++k) {
            if (in[pos + k] != candidate.cps[k]) {
                same = false;
                break;
            }
        }
        if (!same) {
            continue;
        }
        const std::size_t e = pos + candidate.cps.size();
        if (!at_word_boundary(in, e)) {
            continue;
        }
        *unit = &candidate;
        *end = e;
        return true;
    }
    return false;
}

// _measurement_re = r"\b([0-9]+(\.[0-9]+)?(m|km|km/h|ft|L|tbsp|tsp|h|min|s|°C|°F))\b"
std::optional<Error> rule_measurement(const Cps& in, Cps* out) {
    out->clear();
    const std::size_t n = in.size();
    std::size_t i = 0;
    while (i < n) {
        bool matched = false;
        if (at_word_boundary(in, i) && is_digit_cp(in[i])) {
            const std::size_t max_int = scan_digits(in, i);
            for (std::size_t int_len = max_int - i; int_len >= 1 && !matched; --int_len) {
                const std::size_t after_int = i + int_len;
                if (after_int + 1 < n && in[after_int] == U'.' && is_digit_cp(in[after_int + 1])) {
                    const std::size_t max_frac = scan_digits(in, after_int + 1);
                    for (std::size_t frac_len = max_frac - (after_int + 1); frac_len >= 1 && !matched; --frac_len) {
                        const UnitDef* unit = nullptr;
                        std::size_t uend = 0;
                        if (match_unit_at(in, after_int + 1 + frac_len, &unit, &uend)) {
                            const std::string g1 = cps_to_utf8(in, i, uend);
                            append_ascii(out, expand_measurement(unit->name, g1, true));
                            i = uend;
                            matched = true;
                        }
                    }
                }
                if (!matched) {
                    const UnitDef* unit = nullptr;
                    std::size_t uend = 0;
                    if (match_unit_at(in, after_int, &unit, &uend)) {
                        const std::string g1 = cps_to_utf8(in, i, uend);
                        append_ascii(out, expand_measurement(unit->name, g1, false));
                        i = uend;
                        matched = true;
                    }
                }
            }
        }
        if (!matched) {
            out->push_back(in[i]);
            ++i;
        }
    }
    return std::nullopt;
}

// $ / £ 金额
std::optional<Error> expand_money(const std::string& group, bool pounds, std::string* out) {
    const std::vector<std::string> parts = py_split(group, ".", -1);
    if (parts.size() > 2) {
        *out = group + (pounds ? " pounds" : " dollars");
        return std::nullopt;
    }
    unsigned long long whole = 0;
    unsigned long long cents = 0;
    if (!parts[0].empty() && !parse_uint(parts[0], &whole)) {
        return make_error("en_normalize_money", "invalid money integer part", group);
    }
    if (parts.size() > 1 && !parts[1].empty()) {
        std::string padded = parts[1];
        while (padded.size() < 2) {
            padded.push_back('0');
        }
        if (!parse_uint(padded, &cents)) {
            return make_error("en_normalize_money", "invalid money cents part", group);
        }
    }
    std::string result;
    const char* whole_unit = pounds ? "pound" : "dollar";
    const char* whole_units = pounds ? "pounds" : "dollars";
    const char* cent_unit = pounds ? "penny" : "cent";
    const char* cent_units = pounds ? "pence" : "cents";
    if (whole != 0 && cents != 0) {
        result = std::to_string(whole);
        result += " ";
        result += whole == 1 ? whole_unit : whole_units;
        result += " and ";
        result += std::to_string(cents);
        result += " ";
        result += cents == 1 ? cent_unit : cent_units;
    } else if (whole != 0) {
        result = std::to_string(whole);
        result += " ";
        result += whole == 1 ? whole_unit : whole_units;
    } else if (cents != 0) {
        result = std::to_string(cents);
        result += " ";
        result += cents == 1 ? cent_unit : cent_units;
    } else {
        result = pounds ? "zero pounds" : "zero dollars";
    }
    *out = std::move(result);
    return std::nullopt;
}

bool is_money_span_char(char32_t c, bool dollar_end) noexcept {
    return is_digit_cp(c) || c == U'.' || c == U',' || (dollar_end && c == U'(');
}

std::optional<Error> rule_money_start(const Cps& in, char32_t symbol, bool pounds, Cps* out) {
    out->clear();
    const std::size_t n = in.size();
    std::size_t i = 0;
    while (i < n) {
        if (in[i] == symbol) {
            std::size_t j = i + 1;
            while (j < n && is_money_span_char(in[j], false)) {
                ++j;
            }
            std::size_t last = j;
            while (last > i + 1 && !is_digit_cp(in[last - 1])) {
                --last;
            }
            if (last > i + 1) {
                std::string rep;
                if (auto err = expand_money(cps_to_utf8(in, i + 1, last), pounds, &rep); err.has_value()) {
                    return err;
                }
                append_ascii(out, rep);
                i = last;
                continue;
            }
        }
        out->push_back(in[i]);
        ++i;
    }
    return std::nullopt;
}

std::optional<Error> rule_money_end(const Cps& in, char32_t symbol, bool pounds, bool dollar_end, Cps* out) {
    out->clear();
    const std::size_t n = in.size();
    std::size_t i = 0;
    while (i < n) {
        if (in[i] == symbol && i > 0 && is_digit_cp(in[i - 1])) {
            std::size_t j = i;
            while (j > 0 && is_money_span_char(in[j - 1], dollar_end)) {
                --j;
            }
            // 注意：扫描到 symbol 时，group 的字符已经在本次 pass 里被原样输出过，
            // Python re.sub 的匹配从 group 起点开始，因此这里要把已输出的 group 回退掉。
            const std::size_t emitted = i - j;
            if (out->size() < emitted) {
                return make_error("en_normalize_money", "internal money span bookkeeping", std::string());
            }
            out->resize(out->size() - emitted);
            std::string rep;
            if (auto err = expand_money(cps_to_utf8(in, j, i), pounds, &rep); err.has_value()) {
                return err;
            }
            append_ascii(out, rep);
            i = i + 1;
            continue;
        }
        out->push_back(in[i]);
        ++i;
    }
    return std::nullopt;
}

// _decimal_number_re = r"([0-9]+\.\s*[0-9]+)"
std::optional<Error> rule_decimal(const Cps& in, Cps* out) {
    out->clear();
    const std::size_t n = in.size();
    std::size_t i = 0;
    while (i < n) {
        if (is_digit_cp(in[i])) {
            const std::size_t int_end = scan_digits(in, i);
            if (int_end < n && in[int_end] == U'.') {
                std::size_t k = int_end + 1;
                while (k < n && py_is_space(in[k])) {
                    ++k;
                }
                if (k < n && is_digit_cp(in[k])) {
                    const std::size_t frac_end = scan_digits(in, k);
                    std::string intpart = digits_to_string(in, i, int_end);
                    std::vector<std::string> words;
                    for (std::size_t t = int_end + 1; t < frac_end; ++t) {
                        words.push_back(gsv::utf8::encode(in[t]));
                    }
                    append_ascii(out, intpart);
                    append_ascii(out, " point ");
                    append_ascii(out, py_join(words, " "));
                    i = frac_end;
                    continue;
                }
            }
        }
        out->push_back(in[i]);
        ++i;
    }
    return std::nullopt;
}

// _fraction_re = r"([0-9]+/[0-9]+)" -> _expend_fraction
std::optional<Error> rule_fraction(const Cps& in, Cps* out) {
    out->clear();
    const std::size_t n = in.size();
    std::size_t i = 0;
    while (i < n) {
        if (is_digit_cp(in[i])) {
            const std::size_t num_end = scan_digits(in, i);
            if (num_end + 1 < n && in[num_end] == U'/' && is_digit_cp(in[num_end + 1])) {
                const std::size_t den_end = scan_digits(in, num_end + 1);
                const std::string numerator = canonical_digits(digits_to_string(in, i, num_end));
                const std::string denominator = canonical_digits(digits_to_string(in, num_end + 1, den_end));
                std::string numerator_part;
                if (auto err = inflect_number_to_words(numerator, 0, "and", "zero", &numerator_part);
                    err.has_value()) {
                    return err;
                }
                std::string result;
                if (denominator == "2") {
                    result = numerator_part + " " + (numerator == "1" ? "half" : "halves");
                } else if (denominator == "1") {
                    result = numerator_part;
                } else {
                    std::string den_words;
                    if (auto err = inflect_number_to_words(denominator, 0, "and", "zero", &den_words);
                        err.has_value()) {
                        return err;
                    }
                    std::string denominator_part;
                    if (auto err = inflect_ordinal(den_words, &denominator_part); err.has_value()) {
                        return err;
                    }
                    if (numerator != "0" && numerator != "1") {
                        denominator_part.push_back('s');
                    }
                    result = numerator_part + " " + denominator_part;
                }
                append_ascii(out, result);
                i = den_end;
                continue;
            }
        }
        out->push_back(in[i]);
        ++i;
    }
    return std::nullopt;
}

// _ordinal_re = r"[0-9]+(st|nd|rd|th)" -> _expand_ordinal
std::optional<Error> rule_ordinal(const Cps& in, Cps* out) {
    out->clear();
    const std::size_t n = in.size();
    std::size_t i = 0;
    while (i < n) {
        if (is_digit_cp(in[i])) {
            const std::size_t digits_end = scan_digits(in, i);
            if (digits_end + 1 < n) {
                const char32_t a = in[digits_end];
                const char32_t b = in[digits_end + 1];
                if ((a == U's' && b == U't') || (a == U'n' && b == U'd') || (a == U'r' && b == U'd') ||
                    (a == U't' && b == U'h')) {
                    const std::string group0 = cps_to_utf8(in, i, digits_end + 2);
                    std::string words;
                    if (auto err = inflect_number_to_words(group0, 0, "and", "zero", &words); err.has_value()) {
                        return err;
                    }
                    append_ascii(out, words);
                    i = digits_end + 2;
                    continue;
                }
            }
        }
        out->push_back(in[i]);
        ++i;
    }
    return std::nullopt;
}

// _expand_number：数字读法（含 1000~3000 的特殊处理）
std::optional<Error> expand_number(std::string_view raw, std::string* out) {
    const std::string n = canonical_digits(raw);
    if (n.size() <= 4) {
        const int val = std::stoi(n);
        if (val > 1000 && val < 3000) {
            if (val == 2000) {
                *out = "two thousand";
                return std::nullopt;
            }
            if (val > 2000 && val < 2010) {
                std::string tail;
                if (auto err = inflect_number_to_words(std::to_string(val % 100), 0, "and", "zero", &tail);
                    err.has_value()) {
                    return err;
                }
                *out = "two thousand " + tail;
                return std::nullopt;
            }
            if (val % 100 == 0) {
                std::string quotient;
                if (auto err = inflect_number_to_words(std::to_string(val / 100), 0, "and", "zero", &quotient);
                    err.has_value()) {
                    return err;
                }
                *out = quotient + " hundred";
                return std::nullopt;
            }
            std::string words;
            if (auto err = inflect_number_to_words(n, 2, "", "oh", &words); err.has_value()) {
                return err;
            }
            *out = replace_all(words, ", ", " ");
            return std::nullopt;
        }
    }
    return inflect_number_to_words(n, 0, "", "zero", out);
}

// _number_re = r"[0-9]+"
std::optional<Error> rule_number(const Cps& in, Cps* out) {
    out->clear();
    const std::size_t n = in.size();
    std::size_t i = 0;
    while (i < n) {
        if (is_digit_cp(in[i])) {
            const std::size_t j = scan_digits(in, i);
            std::string words;
            if (auto err = expand_number(digits_to_string(in, i, j), &words); err.has_value()) {
                return err;
            }
            append_ascii(out, words);
            i = j;
            continue;
        }
        out->push_back(in[i]);
        ++i;
    }
    return std::nullopt;
}

// unicodedata.normalize("NFD", text) 后去掉 Mn（用生成表；非表中字符原样保留，之后被 filter 删除）
Cps strip_accents(const Cps& in) {
    static constexpr std::size_t kTableSize = sizeof(generated::kNfdTable) / sizeof(generated::kNfdTable[0]);
    Cps out;
    out.reserve(in.size());
    for (const char32_t cp : in) {
        std::size_t lo = 0;
        std::size_t hi = kTableSize;
        const generated::NfdEntry* found = nullptr;
        while (lo < hi) {
            const std::size_t mid = lo + (hi - lo) / 2;
            if (generated::kNfdTable[mid].cp < cp) {
                lo = mid + 1;
            } else if (generated::kNfdTable[mid].cp > cp) {
                hi = mid;
            } else {
                found = &generated::kNfdTable[mid];
                break;
            }
        }
        if (found != nullptr) {
            const Cps stripped = to_cps(found->stripped);
            out.insert(out.end(), stripped.begin(), stripped.end());
        } else {
            out.push_back(cp);
        }
    }
    return out;
}

Cps rule_percent(const Cps& in) {
    Cps out;
    out.reserve(in.size());
    for (const char32_t cp : in) {
        if (cp == U'%') {
            append_ascii(&out, " percent");
        } else {
            out.push_back(cp);
        }
    }
    return out;
}

Cps rule_filter(const Cps& in) {
    Cps out;
    out.reserve(in.size());
    for (const char32_t cp : in) {
        if (is_allowed_after_normalize(cp)) {
            out.push_back(cp);
        }
    }
    return out;
}

// re.sub(r"(?i)i\.e\.", "that is", text) / re.sub(r"(?i)e\.g\.", "for example", text)
Cps rule_literal_ci(const Cps& in, std::array<char32_t, 4> pattern, std::string_view replacement) {
    Cps out;
    out.reserve(in.size());
    const std::size_t n = in.size();
    std::size_t i = 0;
    while (i < n) {
        bool same = i + 4 <= n;
        if (same) {
            for (std::size_t k = 0; k < 4; ++k) {
                char32_t want = pattern[k];
                // 字母大小写不敏感（ASCII 即可；此处文本已被 filter 成 ASCII）
                if (is_ascii_lower(want) || is_ascii_upper(want)) {
                    if (ascii_lower(in[i + k]) != ascii_lower(want)) {
                        same = false;
                        break;
                    }
                } else if (in[i + k] != want) {
                    same = false;
                    break;
                }
            }
        }
        if (same) {
            append_ascii(&out, replacement);
            i += 4;
            continue;
        }
        out.push_back(in[i]);
        ++i;
    }
    return out;
}

// re.sub(r"(?<!^)(?<![\s])([A-Z])", r" \1", text)
Cps rule_split_uppercase(const Cps& in) {
    Cps out;
    out.reserve(in.size() + 8);
    for (std::size_t i = 0; i < in.size(); ++i) {
        const char32_t cp = in[i];
        if (is_ascii_upper(cp) && i > 0 && !py_is_space(in[i - 1])) {
            out.push_back(U' ');
        }
        out.push_back(cp);
    }
    return out;
}

}  // namespace

// ---------------------------------------------------------------------------
// 对外接口
// ---------------------------------------------------------------------------

std::string apply_en_rep_map(std::string_view text) { return apply_rep_map_impl(to_cps(text)); }

std::string replace_consecutive_punctuation_en(std::string_view text) {
    // english.py: punctuation = ["!", "?", "…", ",", ".", "-"]（text.symbols）
    const Cps in = to_cps(text);
    Cps out;
    out.reserve(in.size());
    const std::size_t n = in.size();
    auto is_punct = [](char32_t c) {
        return c == U'!' || c == U'?' || c == 0x2026 || c == U',' || c == U'.' || c == U'-';
    };
    std::size_t i = 0;
    while (i < n) {
        const char32_t cp = in[i];
        if (is_punct(cp) || py_is_space(cp)) {
            std::size_t j = i + 1;
            while (j < n && is_punct(in[j])) {
                ++j;
            }
            if (j > i + 1) {
                out.push_back(cp);
                i = j;
                continue;
            }
        }
        out.push_back(cp);
        ++i;
    }
    return gsv::utf8::from_codepoints(out);
}

std::optional<Error> expend_normalize(std::string_view text, std::string* out) {
    Cps cps = to_cps(text);
    Cps stage;

    if (auto err = rule_ordinal_number(cps, &stage); err.has_value()) {
        return err;
    }
    cps = std::move(stage);
    apply_asmd_loop(cps, &stage);
    cps = std::move(stage);
    if (auto err = rule_integer(cps, &stage); err.has_value()) {
        return err;
    }
    cps = std::move(stage);
    if (auto err = rule_comma_number(cps, &stage); err.has_value()) {
        return err;
    }
    cps = std::move(stage);
    if (auto err = rule_time(cps, &stage); err.has_value()) {
        return err;
    }
    cps = std::move(stage);
    if (auto err = rule_measurement(cps, &stage); err.has_value()) {
        return err;
    }
    cps = std::move(stage);
    if (auto err = rule_money_start(cps, 0x00A3, true, &stage); err.has_value()) {
        return err;
    }
    cps = std::move(stage);
    if (auto err = rule_money_end(cps, 0x00A3, true, false, &stage); err.has_value()) {
        return err;
    }
    cps = std::move(stage);
    if (auto err = rule_money_start(cps, U'$', false, &stage); err.has_value()) {
        return err;
    }
    cps = std::move(stage);
    if (auto err = rule_money_end(cps, U'$', false, true, &stage); err.has_value()) {
        return err;
    }
    cps = std::move(stage);
    if (auto err = rule_decimal(cps, &stage); err.has_value()) {
        return err;
    }
    cps = std::move(stage);
    if (auto err = rule_fraction(cps, &stage); err.has_value()) {
        return err;
    }
    cps = std::move(stage);
    if (auto err = rule_ordinal(cps, &stage); err.has_value()) {
        return err;
    }
    cps = std::move(stage);
    if (auto err = rule_number(cps, &stage); err.has_value()) {
        return err;
    }
    cps = strip_accents(stage);
    cps = rule_percent(cps);
    cps = rule_filter(cps);
    cps = rule_literal_ci(cps, {U'i', U'.', U'e', U'.'}, "that is");
    cps = rule_literal_ci(cps, {U'e', U'.', U'g', U'.'}, "for example");
    cps = rule_split_uppercase(cps);
    *out = gsv::utf8::from_codepoints(cps);
    return std::nullopt;
}

std::optional<Error> text_normalize(std::string_view text, std::string* out) {
    const std::string mapped = apply_en_rep_map(text);
    std::string normalized;
    if (auto err = expend_normalize(mapped, &normalized); err.has_value()) {
        return err;
    }
    *out = replace_consecutive_punctuation_en(normalized);
    return std::nullopt;
}

}  // namespace gsv::frontend::en
