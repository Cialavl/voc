module;

#include <cstdint>

module tvlib.runtime;
import std;
import tvlib.detail;
import tvlib.support;

extern "C++" {
namespace tvlib::detail::text {
namespace {

using u32 = std::uint32_t;

bool is_space(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

bool is_sentence_end(u32 cp) {
    switch (cp) {
    case '\n':   // 换行：天然句界
    case 0x3002:  // 。
    case 0xFF01:  // ！
    case 0xFF1F:  // ？
    case 0xFF1B:  // ；
    case 0x2026:  // …
    case '!':
    case '?':
    case ';':
    case '~':
    case 0xFF5E:  // ～
        return true;
    default:
        return false;
    }
}

bool is_clause_end(u32 cp) {
    switch (cp) {
    case 0xFF0C:  // ，
    case 0x3001:  // 、
    case 0xFF1A:  // ：
    case ',':
    case ':':
    case 0x2014:  // —（—— 破折号）
    case 0x2013:  // –
        return true;
    default:
        return false;
    }
}

bool is_closing(u32 cp) {
    switch (cp) {
    case 0x2019:  // ’
    case 0x201D:  // ”
    case 0x3009:  // 〉
    case 0x300B:  // 》
    case 0x300D:  // 」
    case 0x300F:  // 』
    case 0x3011:  // 】
    case 0xFF09:  // ）
    case ')':
    case ']':
    case '}':
    case '"':
    case '\'':
        return true;
    default:
        return false;
    }
}

// '.' 只在「后面是空白 / 标点 / 中文 / 结尾」时算句末：
// "3.5"、"e.g." 这类不会被切断（英文缩写只挡住最常见的「点后接字母」）
bool period_is_sentence_end(std::string_view s, std::size_t next) {
    if (next >= s.size()) return true;
    std::size_t i = next;
    const u32 cp = next_code_point(s, i);
    if (cp == '.' || is_closing(cp)) return true;
    if (cp == ' ' || cp == '\t' || cp == '\r' || cp == '\n') return true;
    if (cp >= 0x3000) return true;   // 全角标点 / CJK
    return false;
}

// 在谓词命中的位置之后切分；连续终止符（！！、……）与收尾引号/括号归入前一句。
// keep_space_after_newline：换行断句时给单元补一个尾随空格——多行文本拼接后仍有停顿，
// 与参考实现把连续空白归一成单个空格的训练语料一致。
template <typename Pred>
std::vector<std::string> split_after(std::string_view s, Pred is_end, bool keep_space_after_newline) {
    std::vector<std::string> out;
    std::size_t start = 0;
    for (std::size_t i = 0; i < s.size();) {
        const u32 cp = next_code_point(s, i);
        if (!is_end(cp, i)) continue;

        bool newline_boundary = cp == '\n';
        // 连续终止符一起吞掉：！！ …… ?! 等
        // （先取出码点再传 j：函数实参求值顺序不确定，不能把 next_code_point(s, j) 和 j 并列传参）
        while (i < s.size()) {
            std::size_t j = i;
            const u32 next_cp = next_code_point(s, j);
            if (!is_end(next_cp, j)) break;
            if (next_cp == '\n') newline_boundary = true;
            i = j;
        }
        // 句末收尾引号/括号跟随前句：……。」
        while (i < s.size()) {
            std::size_t j = i;
            if (!is_closing(next_code_point(s, j))) break;
            i = j;
        }
        std::string piece = trim_copy(s.substr(start, i - start));
        if (!piece.empty()) {
            if (keep_space_after_newline && newline_boundary) piece += ' ';
            out.push_back(std::move(piece));
        }
        start = i;
    }
    if (start < s.size()) {
        std::string piece = trim_copy(s.substr(start));
        if (!piece.empty()) out.push_back(std::move(piece));
    }
    return out;
}

bool fits(std::string_view text, double max_seconds) {
    return max_seconds <= 0.0 || approx_seconds(text, 1e9) <= max_seconds;
}

// 按字符数把一段文本平衡切开（按 UTF-8 码点边界，不会切坏多字节字符）
std::vector<std::string> split_balanced(std::string_view text, std::size_t target_chars) {
    std::vector<std::size_t> bounds;
    bounds.reserve(text.size());
    for (std::size_t i = 0; i < text.size();) {
        bounds.push_back(i);
        next_code_point(text, i);
    }
    bounds.push_back(text.size());

    const std::size_t count = bounds.size() - 1;
    if (count <= 1) return {std::string(text)};
    const std::size_t target = std::clamp<std::size_t>(target_chars, 1, count);
    const std::size_t pieces = (count + target - 1) / target;
    const std::size_t per = (count + pieces - 1) / pieces;

    std::vector<std::string> out;
    for (std::size_t begin = 0; begin < count; begin += per) {
        const std::size_t end = std::min(count, begin + per);
        out.emplace_back(text.substr(bounds[begin], bounds[end] - bounds[begin]));
    }
    return out;
}

// 以中文 0.21s/字为基准估算「这段预算能放多少字」（最保守，切完一定装得下）
std::size_t chars_for_seconds(double seconds) {
    const double chars = seconds / 0.21;
    if (!(chars >= 1.0)) return 1;
    return static_cast<std::size_t>(chars);
}

std::vector<std::string> split_words(std::string_view text) {
    std::vector<std::string> out;
    std::size_t i = 0;
    while (i < text.size()) {
        while (i < text.size() && is_space(text[i])) ++i;
        const std::size_t start = i;
        while (i < text.size() && !is_space(text[i])) ++i;
        if (i > start) out.emplace_back(text.substr(start, i - start));
    }
    return out;
}

// 降级拆分：整段装不下 → 子句标点 → 空白词 → 字符平衡硬切（最后手段）。
void emit_fitted(std::string_view text, double max_seconds, Segmentation& seg, int depth) {
    std::string piece = trim_copy(text);
    if (piece.empty()) return;
    // 已经装得下、或小到没法再拆（单个码点仍有 0.21s 估价）→ 直接作为一个单元
    if (fits(piece, max_seconds) || piece.size() <= 4 || depth >= 8) {
        seg.units.push_back(std::move(piece));
        return;
    }

    const auto clauses = split_clauses(piece);
    if (clauses.size() > 1) {
        seg.clause_splits += static_cast<int>(clauses.size()) - 1;
        for (const auto& clause : clauses) emit_fitted(clause, max_seconds, seg, depth + 1);
        return;
    }

    const auto words = split_words(piece);
    if (words.size() > 1) {
        for (const auto& word : words) emit_fitted(word, max_seconds, seg, depth + 1);
        return;
    }

    ++seg.hard_splits;
    const auto parts = split_balanced(piece, chars_for_seconds(max_seconds));
    for (const auto& part : parts) emit_fitted(part, max_seconds, seg, depth + 1);
}

} // namespace

std::vector<std::string> split_sentences(std::string_view text) {
    return split_after(
        text,
        [text](u32 cp, std::size_t next) {
            if (cp == '.') return period_is_sentence_end(text, next);
            return is_sentence_end(cp);
        },
        /*keep_space_after_newline=*/true);
}

std::vector<std::string> split_clauses(std::string_view text) {
    return split_after(text, [](u32 cp, std::size_t) { return is_clause_end(cp); },
                       /*keep_space_after_newline=*/false);
}

Segmentation segment(std::string_view text, double max_seconds) {
    Segmentation seg;
    for (auto& sentence : split_sentences(text)) {
        ++seg.sentences;
        if (fits(sentence, max_seconds)) {
            seg.units.push_back(std::move(sentence));
            continue;
        }
        ++seg.oversized;
        emit_fitted(sentence, max_seconds, seg, 0);
    }
    return seg;
}

} // namespace tvlib::detail::text
} // extern "C++"
