#include "frontend/en/en_tokenizer.hpp"

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include "frontend/en/en_common.hpp"

namespace gsv::frontend::en {
namespace {

using Cps = std::vector<char32_t>;

bool is_letter_or_number(char32_t cp) noexcept {
    if (cp < 0x80) {
        return is_ascii_alnum(cp);
    }
    return py_is_word(cp);  // 近似：非 ASCII word 字符按 L/N 处理（本模块可达域为 ASCII）
}

bool is_space_cp(const Cps& c, std::size_t i) noexcept { return i < c.size() && py_is_space(c[i]); }

std::string slice_utf8(const Cps& c, std::size_t begin, std::size_t end) {
    return gsv::utf8::from_codepoints(
        Cps(c.begin() + static_cast<std::ptrdiff_t>(begin), c.begin() + static_cast<std::ptrdiff_t>(end)));
}

bool is_alnum(char32_t cp) noexcept {
    if (cp < 0x80) {
        return is_ascii_alnum(cp);
    }
    return py_is_word(cp);
}

// URLS 的裸域名分支：
//   (?<!@)[a-z0-9]+(?:[.\-][a-z0-9]+){0,126}[.](?:[a-z]{2,13})\b/? (?!@)
// （协议分支需要 ':'，normalize 输出域不含 ':'，不可达）
class NakedDomainMatcher {
public:
    explicit NakedDomainMatcher(const Cps& c) : c_(c) {}

    bool match(std::size_t start, std::size_t* end) const {
        // [a-z0-9]+ 贪婪：长度从长到短
        const std::size_t run_end = alnum_run_end(start);
        for (std::size_t prefix_end = run_end; prefix_end > start; --prefix_end) {
            if (const std::size_t e = try_reps(prefix_end, 0, 0); e != kFail) {
                *end = e;
                return true;
            }
        }
        return false;
    }

private:
    static constexpr std::size_t kFail = static_cast<std::size_t>(-1);

    // URLS 用 regex.I（大小写不敏感），字符类为 ASCII [a-z0-9] / [a-z]
    std::size_t alnum_run_end(std::size_t pos) const {
        while (pos < c_.size() && is_ascii_alnum(c_[pos])) {
            ++pos;
        }
        return pos;
    }

    std::size_t letter_run_end(std::size_t pos) const {
        while (pos < c_.size() && is_ascii_alpha(c_[pos])) {
            ++pos;
        }
        return pos;
    }

    // (?:[.\-][a-z0-9]+){0,126} 的贪婪回溯；贪婪顺序：先尝试更多 rep，再尝试结尾
    std::size_t try_reps(std::size_t pos, int reps, int depth) const {
        if (depth > 64) {
            return kFail;
        }
        if (reps < 126 && pos + 1 < c_.size()) {
            const char32_t sep = c_[pos];
            if (sep == U'.' || sep == U'-') {
                const std::size_t run_end = alnum_run_end(pos + 1);
                for (std::size_t after = run_end; after > pos + 1; --after) {
                    if (const std::size_t e = try_reps(after, reps + 1, depth + 1); e != kFail) {
                        return e;
                    }
                }
            }
        }
        // [.](?:[a-z]{2,13})\b
        if (pos < c_.size() && c_[pos] == U'.') {
            const std::size_t letters_end = letter_run_end(pos + 1);
            const std::size_t max_letters = letters_end - (pos + 1);
            const std::size_t upper = max_letters < 13 ? max_letters : 13;
            for (std::size_t len = upper; len >= 2; --len) {
                const std::size_t q = pos + 1 + len;
                const bool boundary = (q >= c_.size()) || !py_is_word(c_[q]);
                if (boundary) {
                    std::size_t e = q;
                    // (?!@) —— 域内无 '@'，此处照抄判断以防万一
                    if (e < c_.size() && c_[e] == U'/') {
                        ++e;
                    }
                    if (!(e < c_.size() && c_[e] == U'@')) {
                        return e;
                    }
                }
            }
        }
        return kFail;
    }

    const Cps& c_;
};

// WORD_RE 的最后一个分支：
//   (?:[^\W\d_](?:[^\W\d_]|['\-_])+[^\W\d_])
//   | (?:[+\-]?\d+[,/.:-]\d+[+\-]?)
//   | (?:[\w_]+)
//   | (?:\.(?:[^\S\r\n]*\.){1,})
//   | (?:\S)
bool try_word_tail(const Cps& c, std::size_t i, std::size_t* end) {
    const std::size_t n = c.size();
    const auto is_mid = [](char32_t cp) { return is_alnum(cp) || cp == U'\'' || cp == U'-' || cp == U'_'; };
    // 分支 1：words with apostrophes or dashes
    if (i < n && is_alnum(c[i]) && !is_ascii_digit(c[i])) {
        std::size_t j = i + 1;
        while (j < n && is_mid(c[j])) {
            ++j;
        }
        while (j > i + 1 && !(is_alnum(c[j - 1]) && !is_ascii_digit(c[j - 1]))) {
            --j;
        }
        if (j >= i + 3) {
            *end = j;
            return true;
        }
    }
    // 分支 2：numbers, including fractions, decimals（域内无数字，保留实现）
    if (i < n && (is_ascii_digit(c[i]) || c[i] == U'+' || c[i] == U'-')) {
        std::size_t p = i;
        if (c[p] == U'+' || c[p] == U'-') {
            ++p;
        }
        const std::size_t digits_begin = p;
        while (p < n && is_ascii_digit(c[p])) {
            ++p;
        }
        if (p > digits_begin && p < n) {
            const char32_t sep = c[p];
            if (sep == U',' || sep == U'/' || sep == U'.' || sep == U':' || sep == U'-') {
                std::size_t q = p + 1;
                while (q < n && is_ascii_digit(c[q])) {
                    ++q;
                }
                if (q > p + 1) {
                    if (q < n && (c[q] == U'+' || c[q] == U'-')) {
                        ++q;
                    }
                    *end = q;
                    return true;
                }
            }
        }
    }
    // 分支 3：[\w_]+
    if (i < n && (py_is_word(c[i]) || c[i] == U'_')) {
        std::size_t j = i;
        while (j < n && (py_is_word(c[j]) || c[j] == U'_')) {
            ++j;
        }
        *end = j;
        return true;
    }
    // 分支 4：ellipsis dots  (?:\.(?:[^\S\r\n]*\.){1,})
    if (i < n && c[i] == U'.') {
        std::size_t pos = i + 1;
        std::size_t best = i;  // 尚未形成匹配
        bool any = false;
        while (true) {
            std::size_t p = pos;
            while (p < n && py_is_space(c[p]) && c[p] != U'\r' && c[p] != U'\n') {
                ++p;
            }
            if (p < n && c[p] == U'.') {
                pos = p + 1;
                best = pos;
                any = true;
                continue;
            }
            break;
        }
        if (any && best > i + 1) {
            *end = best;
            return true;
        }
    }
    // 分支 5：\S
    if (i < n && !py_is_space(c[i])) {
        *end = i + 1;
        return true;
    }
    return false;
}

}  // namespace

std::string hang_collapse(std::string_view text) {
    const Cps c = to_cps(text);
    Cps out;
    out.reserve(c.size());
    std::size_t i = 0;
    while (i < c.size()) {
        std::size_t j = i + 1;
        while (j < c.size() && c[j] == c[i]) {
            ++j;
        }
        const std::size_t run = j - i;
        if (!is_letter_or_number(c[i]) && run >= 4) {
            for (int k = 0; k < 3; ++k) {
                out.push_back(c[i]);
            }
        } else {
            for (std::size_t k = i; k < j; ++k) {
                out.push_back(c[k]);
            }
        }
        i = j;
    }
    return gsv::utf8::from_codepoints(out);
}

std::vector<std::string> tweet_tokenize(std::string_view text) {
    const Cps c = to_cps(hang_collapse(text));
    std::vector<std::string> tokens;
    std::size_t i = 0;
    const std::size_t n = c.size();
    while (i < n) {
        if (py_is_space(c[i])) {
            ++i;
            continue;
        }
        std::size_t end = 0;
        bool matched = false;
        if (i < n && is_ascii_alnum(c[i])) {
            const NakedDomainMatcher matcher(c);
            if (matcher.match(i, &end)) {
                matched = true;
            }
        }
        if (!matched && try_word_tail(c, i, &end)) {
            matched = true;
        }
        if (!matched) {
            end = i + 1;
        }
        tokens.push_back(slice_utf8(c, i, end));
        i = end;
    }
    return tokens;
}

}  // namespace gsv::frontend::en
