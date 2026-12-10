#include "frontend/en/en_inflect.hpp"

#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "frontend/en/en_common.hpp"

namespace gsv::frontend::en {
namespace {

constexpr std::array<std::string_view, 10> kUnit = {"",     "one", "two",   "three", "four",
                                                    "five", "six", "seven", "eight", "nine"};
constexpr std::array<std::string_view, 10> kTeen = {"ten",    "eleven",  "twelve",    "thirteen", "fourteen",
                                                    "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"};
constexpr std::array<std::string_view, 10> kTen = {"",      "",       "twenty",  "thirty", "forty",
                                                   "fifty", "sixty",  "seventy", "eighty", "ninety"};
// inflect.mill：index 0 是 " "（不是空串），见 inflect 7.6.0 __init__.py:1943-1956。
constexpr std::array<std::string_view, 12> kMill = {
    " ",          " thousand",   " million",     " billion",      " trillion",    " quadrillion",
    " quintillion", " sextillion", " septillion", " octillion",   " nonillion",   " decillion"};

bool nth_suff_contains(std::string_view s) noexcept {
    return s == "th" || s == "st" || s == "nd" || s == "rd";
}

// inflect.nth：{0..9, 11, 12, 13} -> 后缀；其余返回 nullopt。
std::optional<std::string_view> nth_lookup(int key) noexcept {
    if (key < 0 || key > 13) {
        return std::nullopt;
    }
    if (key >= 11) {
        return std::string_view("th");
    }
    switch (key) {
        case 1:
            return std::string_view("st");
        case 2:
            return std::string_view("nd");
        case 3:
            return std::string_view("rd");
        default:
            return std::string_view("th");
    }
}

bool all_zero_digits(std::string_view s) noexcept {
    for (const char c : s) {
        if (c != '0') {
            return false;
        }
    }
    return true;
}

// inflect.engine._sub_ord：对英文数词串做序数化（ordinal_suff 正则的等价实现）。
std::string sub_ord(std::string_view val) {
    struct Rule {
        std::string_view suffix;
        std::string_view replacement;
    };
    static constexpr std::array<Rule, 8> kRules = {{{"ty", "tieth"},
                                                    {"one", "first"},
                                                    {"two", "second"},
                                                    {"three", "third"},
                                                    {"five", "fifth"},
                                                    {"eight", "eighth"},
                                                    {"nine", "ninth"},
                                                    {"twelve", "twelfth"}}};
    const Rule* best = nullptr;
    for (const Rule& rule : kRules) {
        if (val.size() >= rule.suffix.size() && ends_with(val, rule.suffix)) {
            // 正则是 leftmost 匹配：起点最小 == 匹配后缀最长
            if (best == nullptr || rule.suffix.size() > best->suffix.size()) {
                best = &rule;
            }
        }
    }
    if (best != nullptr) {
        std::string out(val.substr(0, val.size() - best->suffix.size()));
        out.append(best->replacement);
        return out;
    }
    return std::string(val) + "th";
}

std::string mill_at(int index, bool* overflow) {
    if (index < 0 || index >= static_cast<int>(kMill.size())) {
        *overflow = true;
        return " ";
    }
    return std::string(kMill[static_cast<std::size_t>(index)]);
}

std::string tenfn(int tens, int units, int mindex, bool* overflow) {
    if (tens != 1) {
        std::string out(kTen[static_cast<std::size_t>(tens)]);
        if (tens != 0 && units != 0) {
            out.push_back('-');
        }
        out.append(kUnit[static_cast<std::size_t>(units)]);
        out.append(mill_at(mindex, overflow));
        return out;
    }
    std::string out(kTeen[static_cast<std::size_t>(units)]);
    out.append(mill_at(mindex, overflow));
    return out;
}

std::string unitfn(int units, int mindex, bool* overflow) {
    std::string out(kUnit[static_cast<std::size_t>(units)]);
    out.append(mill_at(mindex, overflow));
    return out;
}

// inflect.hundfn：注意内部 tenfn 用默认 mindex=0，再单独追加 millfn(mindex)。
std::string hundfn(int hundreds, int tens, int units, int mindex, std::string_view andword, bool* overflow) {
    if (hundreds != 0) {
        std::string out(kUnit[static_cast<std::size_t>(hundreds)]);
        out.append(" hundred");
        if (tens != 0 || units != 0) {
            out.push_back(' ');
            out.append(andword);
            out.push_back(' ');
        }
        out.append(tenfn(tens, units, 0, overflow));
        out.append(mill_at(mindex, overflow));
        out.append(", ");
        return out;
    }
    if (tens != 0 || units != 0) {
        std::string out = tenfn(tens, units, 0, overflow);
        out.append(mill_at(mindex, overflow));
        out.append(", ");
        return out;
    }
    return {};
}

std::string group1sub(int units, std::string_view one, std::string_view zero) {
    if (units == 1) {
        std::string out = " ";
        out.append(one);
        out.append(", ");
        return out;
    }
    if (units != 0) {
        std::string out(kUnit[static_cast<std::size_t>(units)]);
        out.append(", ");
        return out;
    }
    std::string out = " ";
    out.append(zero);
    out.append(", ");
    return out;
}

std::string group1bsub(int units, std::string_view zero) {
    if (units != 0) {
        std::string out(kUnit[static_cast<std::size_t>(units)]);
        out.append(", ");
        return out;
    }
    std::string out = " ";
    out.append(zero);
    out.append(", ");
    return out;
}

std::string group2sub(int tens, int units, std::string_view zero, bool* overflow) {
    if (tens != 0) {
        std::string out = tenfn(tens, units, 0, overflow);
        out.append(", ");
        return out;
    }
    std::string out = " ";
    out.append(zero);
    if (units != 0) {
        out.push_back(' ');
        out.append(kUnit[static_cast<std::size_t>(units)]);
    } else {
        out.push_back(' ');
        out.append(zero);
    }
    out.append(", ");
    return out;
}

std::string group3sub(int hundreds, int tens, int units, std::string_view one, std::string_view zero,
                      bool* overflow) {
    std::string hunword;
    if (hundreds == 1) {
        hunword = " ";
        hunword.append(one);
    } else if (hundreds != 0) {
        hunword = std::string(kUnit[static_cast<std::size_t>(hundreds)]);
    } else {
        hunword = " ";
        hunword.append(zero);
    }
    std::string tenword;
    if (tens != 0) {
        tenword = tenfn(tens, units, 0, overflow);
    } else if (units != 0) {
        tenword = " ";
        tenword.append(zero);
        tenword.push_back(' ');
        tenword.append(kUnit[static_cast<std::size_t>(units)]);
    } else {
        tenword = " ";
        tenword.append(zero);
        tenword.push_back(' ');
        tenword.append(zero);
    }
    std::string out = hunword;
    out.push_back(' ');
    out.append(tenword);
    out.append(", ");
    return out;
}

// inflect._render_group（7.6.0 的按分组渲染，group2 的 1 位数用 group1bsub）。
std::string render_group(std::string_view part, int group, std::string_view one, std::string_view zero,
                         bool* overflow) {
    switch (part.size()) {
        case 1: {
            const int d = static_cast<int>(part[0] - '0');
            return group == 2 ? group1bsub(d, zero) : group1sub(d, one, zero);
        }
        case 2: {
            const int t = static_cast<int>(part[0] - '0');
            const int u = static_cast<int>(part[1] - '0');
            return group2sub(t, u, zero, overflow);
        }
        case 3: {
            const int h = static_cast<int>(part[0] - '0');
            const int t = static_cast<int>(part[1] - '0');
            const int u = static_cast<int>(part[2] - '0');
            return group3sub(h, t, u, one, zero, overflow);
        }
        default:
            return {};
    }
}

// inflect._grouped_from_right
std::vector<std::string> grouped_from_right(std::string_view digits, std::size_t size) {
    std::vector<std::string> parts;
    if (digits.empty()) {
        parts.emplace_back();
        return parts;
    }
    const std::size_t head = (digits.size() - 1) % size + 1;
    parts.emplace_back(digits.substr(0, head));
    for (std::size_t i = head; i < digits.size(); i += size) {
        parts.emplace_back(digits.substr(i, size));
    }
    return parts;
}

// 对应 inflect.engine.enword。
std::optional<Error> enword(std::string_view num, int group, std::string_view one, std::string_view zero,
                            std::string_view andword, std::string* out) {
    bool overflow = false;
    if (group == 1) {
        std::string rendered;
        for (const char c : num) {
            rendered.append(group1sub(static_cast<int>(c - '0'), one, zero));
        }
        *out = std::move(rendered);
        return std::nullopt;
    }
    if (group == 2 || group == 3) {
        std::string rendered;
        for (const std::string& part : grouped_from_right(num, static_cast<std::size_t>(group))) {
            rendered.append(render_group(part, group, one, zero, &overflow));
            if (overflow) {
                return make_error("en_inflect_overflow", "number exceeds inflect mill table", std::string(num));
            }
        }
        *out = std::move(rendered);
        return std::nullopt;
    }
    if (all_zero_digits(num)) {
        *out = std::string(zero);
        return std::nullopt;
    }
    std::string digits;
    digits.reserve(num.size());
    for (const char c : num) {
        if (c >= '0' && c <= '9') {
            digits.push_back(c);
        }
    }
    const std::size_t first_nonzero = digits.find_first_not_of('0');
    digits.erase(0, first_nonzero == std::string::npos ? digits.size() : first_nonzero);
    if (digits.empty()) {
        *out = std::string(zero);
        return std::nullopt;
    }
    if (digits == "1") {
        *out = std::string(one);
        return std::nullopt;
    }
    const std::size_t len = digits.size();
    const std::size_t n_groups = (len + 2) / 3;
    const std::size_t head_len = len - 3 * (n_groups - 1);
    std::string rendered;
    for (std::size_t gi = 0; gi < n_groups; ++gi) {
        const int mindex = static_cast<int>(n_groups - 1 - gi);
        std::string_view part;
        if (gi == 0) {
            part = std::string_view(digits).substr(0, head_len);
        } else {
            part = std::string_view(digits).substr(head_len + (gi - 1) * 3, 3);
        }
        if (part.size() == 3) {
            rendered.append(hundfn(static_cast<int>(part[0] - '0'), static_cast<int>(part[1] - '0'),
                                   static_cast<int>(part[2] - '0'), mindex, andword, &overflow));
        } else if (part.size() == 2) {
            // 最高位组的两位：对应 Python 的 TWO_DIGITS_WORD.sub(tensub, num, 1)
            rendered.append(tenfn(static_cast<int>(part[0] - '0'), static_cast<int>(part[1] - '0'), mindex,
                                  &overflow));
            rendered.append(", ");
        } else if (part.size() == 1) {
            // 最高位组的一位：对应 Python 的 ONE_DIGIT_WORD.sub(unitsub, num, 1)
            rendered.append(unitfn(static_cast<int>(part[0] - '0'), mindex, &overflow));
            rendered.append(", ");
        }
        if (overflow) {
            return make_error("en_inflect_overflow", "number exceeds inflect mill table", std::string(num));
        }
    }
    *out = std::move(rendered);
    return std::nullopt;
}

// Python re.sub(r"\s+,", ",", s)
std::string whitespace_comma(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    std::size_t i = 0;
    while (i < s.size()) {
        const char32_t cp = gsv::utf8::decode_at(s, i).cp;
        if (py_is_space(cp)) {
            std::size_t j = i;
            while (j < s.size() && py_is_space(gsv::utf8::decode_at(s, j).cp)) {
                j += gsv::utf8::decode_at(s, j).bytes;
            }
            if (j < s.size() && s[j] == ',') {
                out.push_back(',');
                i = j + 1;
            } else {
                out.append(s.substr(i, j - i));
                i = j;
            }
        } else {
            out.push_back(s[i]);
            ++i;
        }
    }
    return out;
}

// Python re.sub(r", (\S+)\s+\Z", replacement, s)（最多一个匹配，且锚定在结尾）
std::string comma_word(std::string_view s, std::string_view andword) {
    if (s.empty() || !py_is_space(gsv::utf8::decode_at(s, s.size() - 1).cp)) {
        return std::string(s);
    }
    // 结尾空白串
    std::size_t end = s.size();
    while (end > 0) {
        const gsv::utf8::Decoded d = gsv::utf8::decode_at(s, end - 1);
        if (!py_is_space(d.cp)) {
            break;
        }
        end -= d.bytes;
    }
    // 最后一个 \S+ 词
    std::size_t token_begin = end;
    while (token_begin > 0) {
        const gsv::utf8::Decoded d = gsv::utf8::decode_at(s, token_begin - 1);
        if (py_is_space(d.cp)) {
            break;
        }
        token_begin -= d.bytes;
    }
    if (token_begin == end || token_begin < 2) {
        return std::string(s);
    }
    // 需要紧邻 ", "
    if (s[token_begin - 1] != ' ' || s[token_begin - 2] != ',') {
        return std::string(s);
    }
    std::string out(s.substr(0, token_begin - 2));
    out.push_back(' ');
    out.append(andword);
    out.push_back(' ');
    out.append(s.substr(token_begin, end - token_begin));
    return out;
}

std::optional<Error> handle_chunk(std::string_view chunk, bool is_first, int group, std::string_view andword,
                             std::string_view zero, std::string_view one, std::string* out) {
    std::string digits;
    for (const char c : chunk) {
        if (c >= '0' && c <= '9') {
            digits.push_back(c);
        }
    }
    if (digits.empty()) {
        digits = "0";
    }
    std::string rendered;
    std::optional<Error> err;
    if (group == 0 && !is_first) {
        err = enword(digits, 1, one, zero, andword, &rendered);
    } else {
        err = enword(digits, group, one, zero, andword, &rendered);
    }
    if (err.has_value()) {
        return err;
    }
    if (ends_with(rendered, ", ")) {
        rendered.resize(rendered.size() - 2);
    }
    rendered = whitespace_comma(rendered);
    if (group == 0 && is_first) {
        rendered = comma_word(rendered, andword);
        rendered = whitespace_comma(rendered);
    }
    rendered = collapse_whitespace(rendered);
    *out = py_strip(rendered);
    return std::nullopt;
}

// inflect._chunk_num：按 "." 切分并去掉末尾空串。
void chunk_num(std::string_view num, std::string_view decimal, int group, std::vector<std::string>* chunks,
               bool* finalpoint) {
    *finalpoint = false;
    if (!decimal.empty()) {
        const int max_split = (group != 0) ? -1 : 1;
        *chunks = py_split(num, decimal, max_split);
    } else {
        *chunks = {std::string(num)};
    }
    if (!chunks->empty() && chunks->back().empty()) {
        chunks->pop_back();
        *finalpoint = true;
    }
}

// inflect.engine.number_to_words 的受控移植。
std::optional<Error> number_to_words_impl(std::string_view num_in, int group, std::string_view andword,
                                          std::string_view zero, std::string* out) {
    if (group < 0 || group > 3) {
        return make_error("en_inflect_group", "invalid group for number_to_words");
    }
    constexpr std::string_view kOne = "one";
    constexpr std::string_view kDecimal = "point";
    constexpr std::string_view kComma = ",";

    std::string num(num_in);
    // _get_sign
    std::string sign;
    std::size_t first = 0;
    while (first < num.size() && py_is_space(gsv::utf8::decode_at(num, first).cp)) {
        ++first;
    }
    if (first < num.size()) {
        if (num[first] == '+') {
            sign = "plus";
        } else if (num[first] == '-') {
            sign = "minus";
        }
    }
    if (nth_suff_contains(num)) {
        num = std::string(zero);
    }
    bool myord = num.size() >= 2 && nth_suff_contains(std::string_view(num).substr(num.size() - 2));
    if (myord) {
        num.resize(num.size() - 2);
    }
    std::vector<std::string> chunks;
    bool finalpoint = false;
    chunk_num(num, kDecimal, group, &chunks, &finalpoint);
    if (chunks.empty()) {
        return make_error("en_inflect_empty", "empty number chunks", std::string(num_in));
    }
    const bool loopstart = chunks[0].empty();
    bool first_flag = !loopstart;
    const std::size_t start = loopstart ? 1 : 0;
    for (std::size_t i = start; i < chunks.size(); ++i) {
        std::string handled;
        if (std::optional<Error> err = handle_chunk(chunks[i], first_flag, group, andword, zero, kOne, &handled);
            err.has_value()) {
            return err;
        }
        chunks[i] = std::move(handled);
        first_flag = false;
    }

    std::vector<std::string> numchunks;
    if (!loopstart) {
        numchunks = py_split(chunks[0], ", ");
    }
    if (myord && !numchunks.empty()) {
        numchunks.back() = sub_ord(numchunks.back());
    }
    for (std::size_t i = 1; i < chunks.size(); ++i) {
        numchunks.emplace_back(kDecimal);
        const std::vector<std::string> pieces = py_split(chunks[i], ", ");
        numchunks.insert(numchunks.end(), pieces.begin(), pieces.end());
    }
    if (finalpoint) {
        numchunks.emplace_back(kDecimal);
    }
    if (numchunks.empty()) {
        return make_error("en_inflect_empty", "empty number chunks", std::string(num_in));
    }
    std::string valout;
    if (group != 0) {
        valout = py_join(numchunks, ", ");
    } else {
        // inflect.engine._render
        const std::string first_item = numchunks[0];
        valout = first_item;
        bool first_chunk = !ends_with(first_item, kDecimal);
        for (std::size_t i = 1; i < numchunks.size(); ++i) {
            const std::string& nc = numchunks[i];
            if (nc == kDecimal) {
                first_chunk = false;
            } else if (first_chunk) {
                valout.push_back(',');
            }
            valout.push_back(' ');
            valout.append(nc);
        }
    }
    std::string result;
    if (!sign.empty()) {
        result.append(sign);
        result.push_back(' ');
    }
    result.append(valout);
    *out = std::move(result);
    return std::nullopt;
}

}  // namespace

std::optional<Error> inflect_number_to_words(std::string_view num, int group, std::string_view andword,
                                             std::string_view zero, std::string* out) {
    return number_to_words_impl(num, group, andword, zero, out);
}

std::optional<Error> inflect_ordinal(std::string_view num, std::string* out) {
    const std::string s(num);
    const bool starts_digit = !s.empty() && s[0] >= '0' && s[0] <= '9';
    const bool negative_digit = s.size() >= 2 && s[0] == '-' && s[1] >= '0' && s[1] <= '9';
    if (!starts_digit && !negative_digit) {
        *out = sub_ord(s);
        return std::nullopt;
    }
    int mod100 = 0;
    if (s.find('.') != std::string::npos) {
        // Python: n = int(str_num[-1])；失败则 n = int(str_num[:-1])（只用到 abs(n)%100）
        if (!s.empty() && s.back() >= '0' && s.back() <= '9') {
            mod100 = s.back() - '0';
        } else {
            std::string prefix = s.substr(0, s.size() - 1);
            std::size_t p = 0;
            while (p < prefix.size() && prefix[p] == '-') {
                ++p;
            }
            mod100 = 0;
            for (; p < prefix.size(); ++p) {
                if (prefix[p] >= '0' && prefix[p] <= '9') {
                    mod100 = (mod100 * 10 + (prefix[p] - '0')) % 100;
                }
            }
        }
    } else {
        // n = int(num)：只用到 abs(n) % 100 / % 10，按最后两位数字计算即可
        std::size_t p = 0;
        while (p < s.size() && s[p] == '-') {
            ++p;
        }
        mod100 = 0;
        for (; p < s.size(); ++p) {
            if (s[p] >= '0' && s[p] <= '9') {
                mod100 = (mod100 * 10 + (s[p] - '0')) % 100;
            }
        }
    }
    std::string_view post;
    const std::optional<std::string_view> direct = nth_lookup(mod100);
    if (direct.has_value()) {
        post = *direct;
    } else {
        post = *nth_lookup(mod100 % 10);
    }
    std::string result = s;
    result.append(post);
    *out = std::move(result);
    return std::nullopt;
}

}  // namespace gsv::frontend::en
