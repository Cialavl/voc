// ============================================================================
// src/frontend/lang/lang_chars.hpp —— 语言分段用到的码点级字符类（Python 语义近似）
//
// 依据：split_lang 2.1.1 split/utils.py 的正则、langsegmenter.py 的 full_en/full_cjk
//       正则、以及 Python str 的 isspace/isdigit。所有判定都按 char32_t（码点），
//       与 Python str 的索引/长度语义一致；不使用 UTF-8 字节。
// ============================================================================
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "frontend/lang/lang_golden_tables.hpp"

namespace gsv::frontend::lang::chars {

// Python str.isspace()（同 re 的 \s，Unicode 语义）：C0 空白 + 0x1C-0x1F + Zs。
inline bool is_py_whitespace(char32_t cp) noexcept {
    if (cp >= 0x09 && cp <= 0x0D) return true;
    if (cp >= 0x1C && cp <= 0x1F) return true;
    if (cp == 0x20 || cp == 0x85 || cp == 0xA0 || cp == 0x1680) return true;
    if (cp >= 0x2000 && cp <= 0x200A) return true;
    if (cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000) return true;
    return false;
}

// Python str.isdigit()：Nd（十进制数字）+ 数字型 No（上/下标数字等）。
// 说明：完整 Unicode 表不在此展开；覆盖全部 Nd 区块 + 常见数字型 No（²³¹、⁰⁴-⁹、₀-₉）。
inline bool is_py_digit(char32_t cp) noexcept {
    if (cp >= 0x30 && cp <= 0x39) return true;
    if (cp == 0xB2 || cp == 0xB3 || cp == 0xB9) return true;
    if (cp == 0x2070 || (cp >= 0x2074 && cp <= 0x2079) || (cp >= 0x2080 && cp <= 0x2089)) return true;
    static constexpr std::pair<char32_t, char32_t> kRanges[] = {
        {0x0660, 0x0669}, {0x06F0, 0x06F9}, {0x07C0, 0x07C9}, {0x0966, 0x096F}, {0x09E6, 0x09EF},
        {0x0A66, 0x0A6F}, {0x0AE6, 0x0AEF}, {0x0B66, 0x0B6F}, {0x0BE6, 0x0BEF}, {0x0C66, 0x0C6F},
        {0x0CE6, 0x0CEF}, {0x0D66, 0x0D6F}, {0x0DE6, 0x0DEF}, {0x0E50, 0x0E59}, {0x0ED0, 0x0ED9},
        {0x0F20, 0x0F29}, {0x1040, 0x1049}, {0x1090, 0x1099}, {0x17E0, 0x17E9}, {0x1810, 0x1819},
        {0x1946, 0x194F}, {0x19D0, 0x19D9}, {0x1A80, 0x1A89}, {0x1A90, 0x1A99}, {0x1B50, 0x1B59},
        {0x1BB0, 0x1BB9}, {0x1C40, 0x1C49}, {0x1C50, 0x1C59}, {0xA620, 0xA629}, {0xA8D0, 0xA8D9},
        {0xA900, 0xA909}, {0xA9D0, 0xA9D9}, {0xA9F0, 0xA9F9}, {0xAA50, 0xAA59}, {0xABF0, 0xABF9},
        {0xFF10, 0xFF19}, {0x104A0, 0x104A9}, {0x10D30, 0x10D39}, {0x11066, 0x1106F},
        {0x110F0, 0x110F9}, {0x11136, 0x1113F}, {0x111D0, 0x111D9}, {0x112F0, 0x112F9},
        {0x11450, 0x11459}, {0x114D0, 0x114D9}, {0x11650, 0x11659}, {0x116C0, 0x116C9},
        {0x11730, 0x11739}, {0x118E0, 0x118E9}, {0x11950, 0x11959}, {0x11C50, 0x11C59},
        {0x11D50, 0x11D59}, {0x11DA0, 0x11DA9}, {0x16A60, 0x16A69}, {0x16AC0, 0x16AC9},
        {0x16B50, 0x16B59}, {0x1D7CE, 0x1D7FF}, {0x1E140, 0x1E149}, {0x1E2F0, 0x1E2F9},
        {0x1E950, 0x1E959}, {0x1FBF0, 0x1FBF9},
    };
    for (const auto& r : kRanges) {
        if (cp >= r.first && cp <= r.second) return true;
    }
    return false;
}

// split/utils.py: zh_ja_pattern = [\u4e00-\u9fff\u3040-\u30ff々]（单字符判定）
inline bool is_zh_ja_char(char32_t cp) noexcept {
    return (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3040 && cp <= 0x30FF) || cp == 0x3005;
}

// split/utils.py: hangul_pattern = [\uac00-\ud7af]
inline bool is_hangul_char(char32_t cp) noexcept { return cp >= 0xAC00 && cp <= 0xD7AF; }

// split/utils.py: hiragana_katakana_pattern = [\u3040-\u30ff々]（contains_ja_kana 用）
inline bool is_kana_char(char32_t cp) noexcept {
    return (cp >= 0x3040 && cp <= 0x30FF) || cp == 0x3005;
}

inline bool is_ascii_letter(char32_t cp) noexcept {
    return (cp >= U'A' && cp <= U'Z') || (cp >= U'a' && cp <= U'z');
}
inline bool is_ascii_digit(char32_t cp) noexcept { return cp >= U'0' && cp <= U'9'; }
inline bool is_ascii_alnum(char32_t cp) noexcept { return is_ascii_letter(cp) || is_ascii_digit(cp); }

// langsegmenter.py: full_cjk 内层 pattern = [0-9、-〜。！？.!?… /]+$（单字符判定）
// 字符类展开：0x30-0x39、0x3001-0x301C（、-〜 区间）、！(FF01)、？(FF1F)、. ! ? … 空格 /
inline bool is_full_cjk_class_char(char32_t cp) noexcept {
    if (cp >= 0x30 && cp <= 0x39) return true;
    if (cp >= 0x3001 && cp <= 0x301C) return true;
    if (cp == 0xFF01 || cp == 0xFF1F) return true;
    if (cp == U'.' || cp == U'!' || cp == U'?' || cp == U'/' || cp == U' ') return true;
    if (cp == 0x2026) return true;
    return false;
}

// split_lang 的 PUNCTUATION 字符集（来自 lang_config.json，去重升序）。
inline const std::vector<char32_t>& punctuation_set() {
    static const std::vector<char32_t> set(std::begin(generated::kPunctCodepoints),
                                           std::end(generated::kPunctCodepoints));
    return set;
}
inline bool is_punctuation(char32_t cp) noexcept {
    const auto& set = punctuation_set();
    return std::binary_search(set.begin(), set.end(), cp);
}

// split_jako('ja') 的 kana 字符类：[\\u3041-\\u3096\\u3099\\u309A\\u30A1-\\u30FA\\u30FC]
inline bool is_jako_ja_char(char32_t cp) noexcept {
    return (cp >= 0x3041 && cp <= 0x3096) || cp == 0x3099 || cp == 0x309A ||
           (cp >= 0x30A1 && cp <= 0x30FA) || cp == 0x30FC;
}
// split_jako('ko') 的 hangul 字符类：[\\u1100-\\u11FF\\u3130-\\u318F\\uAC00-\\uD7AF]
inline bool is_jako_ko_char(char32_t cp) noexcept {
    return (cp >= 0x1100 && cp <= 0x11FF) || (cp >= 0x3130 && cp <= 0x318F) ||
           (cp >= 0xAC00 && cp <= 0xD7AF);
}
// split_jako 的中间分隔字符类：[0-9、-〜。！？.!?… ]
inline bool is_jako_sep(char32_t cp) noexcept {
    if (cp >= 0x30 && cp <= 0x39) return true;
    if (cp >= 0x3001 && cp <= 0x301C) return true;
    if (cp == 0xFF01 || cp == 0xFF1F) return true;
    if (cp == U'.' || cp == U'!' || cp == U'?' || cp == U' ') return true;
    if (cp == 0x2026) return true;
    return false;
}

}  // namespace gsv::frontend::lang::chars
