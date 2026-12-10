// ============================================================================
// src/frontend/zh/zh_internal.hpp —— zh g2p 模块内部共用小工具
//
// 设计依据：docs/frontend_design.md §1.2 / §5.1；数据格式见 out/models/frontend/README.md。
// 本头文件只被 src/frontend/zh/*.cpp/hpp 使用，不进入前端公共契约。
// ============================================================================
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "frontend/frontend_types.hpp"
#include "frontend/utf8.hpp"

namespace gsv::frontend::zh {

// tone_sandhi.py / jieba_fast 里的概率下界（必须与 Python 逐位一致）。
inline constexpr double kMinFloat = -3.14e100;

// Python 里 jieba_fast / posseg 使用的 MIN_FLOAT（作为 log 概率缺失值）。
inline Error make_error(std::string code, std::string message, std::string repro = {}) {
    return Error{std::move(code), std::move(message), std::move(repro)};
}

// ---------------------------------------------------------------------------
// 字符类判定（与 Python 正则逐码点等价）
// ---------------------------------------------------------------------------

// pypinyin.constants.RE_HANS 的字符类（单码点版本；RE_HANS.match(c)）。
bool is_han(char32_t cp) noexcept;

// pypinyin.constants RE_HANS 的整串语义：^(?:[...])+$。
bool is_han_run(const char32_t* cps, std::size_t n) noexcept;

// [a-zA-Z]
inline bool is_ascii_alpha(char32_t cp) noexcept {
    return (cp >= U'a' && cp <= U'z') || (cp >= U'A' && cp <= U'Z');
}

// [a-zA-Z0-9]
inline bool is_ascii_alnum(char32_t cp) noexcept {
    return is_ascii_alpha(cp) || (cp >= U'0' && cp <= U'9');
}

inline bool is_ascii_digit(char32_t cp) noexcept { return cp >= U'0' && cp <= U'9'; }

// Python str.isspace() 的常用子集（前端文本域只需 ASCII/全角空格/常见 Unicode 空白）。
bool is_py_space(char32_t cp) noexcept;

// Python str.isnumeric() 的近似（zh 文本域用；fe_p 语料里只会出现中文数字，不是 isnumeric）。
bool is_py_numeric(char32_t cp) noexcept;

// 单个码点的 UTF-8 编码（utf8::encode 的别名，便于在子模块里少写一个命名空间）。
inline std::string encode_cp(char32_t cp) { return utf8::encode(cp); }

// 码点区间 -> UTF-8
std::string cps_to_string(const char32_t* cps, std::size_t n);

// UTF-8 -> 码点
inline std::vector<char32_t> to_cps(std::string_view text) { return utf8::to_codepoints(text); }

// Python len(str)（码点数）
inline std::size_t cp_length(std::string_view text) noexcept { return utf8::length(text); }

// 能否用 UTF-8 字节序比较等价于 Python 码点序：合法 UTF-8 可以，但这里统一按码点比较。
int compare_cps(std::string_view a, std::string_view b) noexcept;

// 返回 cps 中 [begin, end) 的 UTF-8。
std::string slice_cps(const std::vector<char32_t>& cps, std::size_t begin, std::size_t end);

}  // namespace gsv::frontend::zh
