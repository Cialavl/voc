// ============================================================================
// src/frontend/en/en_common.hpp —— 英文前端的公共小工具（内部头，不对外暴露）
//
// 语义约定：尽量逐条复刻 Python 侧对象的行为：
//   - 文本按码点处理（Python str 也是码点），UTF-8 只是存储形式
//   - py_is_space  == Python re 的 \s（Unicode 空白）
//   - py_is_word   == Python re 的 \w（近似；本模块可达域为 ASCII，见各模块说明）
// ============================================================================
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "frontend/frontend_types.hpp"
#include "frontend/utf8.hpp"

namespace gsv::frontend::en {

using Cps = std::vector<char32_t>;

inline Error make_error(std::string code, std::string message, std::string repro = {}) {
    return Error{std::move(code), std::move(message), std::move(repro)};
}

// Python re 的 \s（Unicode 空白）；见 CPython sre 的 WHITESPACE 定义。
bool py_is_space(char32_t cp) noexcept;

// Python re 的 \w 近似（含下划线；ASCII 精确，非 ASCII 走 utf8::is_word_codepoint）。
bool py_is_word(char32_t cp) noexcept;

inline bool is_ascii_digit(char32_t cp) noexcept { return cp >= U'0' && cp <= U'9'; }
inline bool is_ascii_upper(char32_t cp) noexcept { return cp >= U'A' && cp <= U'Z'; }
inline bool is_ascii_lower(char32_t cp) noexcept { return cp >= U'a' && cp <= U'z'; }
inline bool is_ascii_alpha(char32_t cp) noexcept { return is_ascii_upper(cp) || is_ascii_lower(cp); }
inline bool is_ascii_alnum(char32_t cp) noexcept { return is_ascii_alpha(cp) || is_ascii_digit(cp); }
inline char32_t ascii_lower(char32_t cp) noexcept { return is_ascii_upper(cp) ? cp - U'A' + U'a' : cp; }
inline char32_t ascii_upper(char32_t cp) noexcept { return is_ascii_lower(cp) ? cp - U'a' + U'A' : cp; }

// Python str.lower() 的 ASCII 子集（非 ASCII 原样返回）。
std::string lower_ascii(std::string_view s);

// Python str.istitle() 的 ASCII 语义（非 ASCII 视为 uncased；en norm_text 域为 ASCII）。
bool istitle_ascii(std::string_view s);

bool starts_with(std::string_view s, std::string_view prefix) noexcept;
bool ends_with(std::string_view s, std::string_view suffix) noexcept;

// Cps <-> std::string
inline Cps to_cps(std::string_view s) { return gsv::utf8::to_codepoints(s); }
inline std::string from_cps(const Cps& cps) { return gsv::utf8::from_codepoints(cps); }
std::string cps_slice(const Cps& cps, std::size_t begin, std::size_t end);
void append_cps(Cps* out, const Cps& extra);
void append_ascii(Cps* out, std::string_view ascii);

// Python str.strip()（去两端 Unicode 空白）
std::string py_strip(std::string_view s);

// Python str.split(sep) / split(sep, maxsplit)（sep 为非空字面量）
std::vector<std::string> py_split(std::string_view s, std::string_view sep, int maxsplit = -1);

// Python str.splitext? 不需要；保留 join。
std::string py_join(const std::vector<std::string>& parts, std::string_view sep);

// Python re.sub(r"\s+", " ", s)（Unicode 空白折叠）
std::string collapse_whitespace(std::string_view s);

// 把 UTF-8 字符串按码点倒序？不需要。
}  // namespace gsv::frontend::en
