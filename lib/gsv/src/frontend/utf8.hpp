// ============================================================================
// src/frontend/utf8.hpp —— UTF-8 码点迭代（前端所有文本处理都按码点，不按字节）
//
// Python 侧 len(str)/str[i] 都是按码点；C++ 若按字节处理会与 Python 不一致，
// 因此前端统一通过本文件做：解码、按码点计数、按码点切片、码点 <-> UTF-8。
// ============================================================================
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace gsv::utf8 {

// 解码 [pos, pos+n) 处的一个码点；非法序列返回 U+FFFD 并前进 1 字节。
// 返回值：{codepoint, 消耗字节数}。
struct Decoded {
    char32_t cp = 0xFFFD;
    std::size_t bytes = 1;
};
Decoded decode_at(std::string_view s, std::size_t pos) noexcept;

// 迭代器：按码点遍历 UTF-8 字符串（含位置信息，便于切片）。
class Iterator {
public:
    Iterator(std::string_view s, std::size_t pos) noexcept : s_(s), pos_(pos) {}
    bool done() const noexcept { return pos_ >= s_.size(); }
    char32_t peek() const noexcept { return decode_at(s_, pos_).cp; }
    char32_t next() noexcept {
        const Decoded d = decode_at(s_, pos_);
        pos_ += d.bytes;
        return d.cp;
    }
    std::size_t pos() const noexcept { return pos_; }

private:
    std::string_view s_;
    std::size_t pos_ = 0;
};

// 码点个数（Python 的 len(str) 语义）
std::size_t length(std::string_view s) noexcept;

// 按码点转成 vector<char32_t>
std::vector<char32_t> to_codepoints(std::string_view s);

// vector<char32_t> -> UTF-8
std::string from_codepoints(const std::vector<char32_t>& cps);

// 追加一个码点到 UTF-8 字符串
void append_codepoint(std::string& out, char32_t cp);

// 单码点 -> UTF-8
std::string encode(char32_t cp);

// 取第 index 个码点（越界返回 U+FFFD）
char32_t at(std::string_view s, std::size_t index);

// 按码点切片 [begin, end)
std::string slice(std::string_view s, std::size_t begin, std::size_t end);

// 去掉首尾所有属于 strip 集合的码点（对应 Python str.strip(chars)）
std::string strip(std::string_view s, std::string_view strip_chars);

// 去掉首部/尾部
std::string lstrip(std::string_view s, std::string_view strip_chars);
std::string rstrip(std::string_view s, std::string_view strip_chars);

// 是否包含某码点
bool contains(std::string_view s, char32_t cp) noexcept;

// 由码点集合构成的"字符类"判断（例如 splits 集合、punctuation 集合）
bool in_set(char32_t cp, const std::vector<char32_t>& set) noexcept;

// Python str.issubset 语义：s 的所有码点都在 set 中
bool all_in_set(std::string_view s, const std::vector<char32_t>& set) noexcept;

// 是否为 ASCII 数字
inline bool is_ascii_digit(char32_t cp) noexcept { return cp >= U'0' && cp <= U'9'; }

// Python str.isdigit / str.isalnum 的"足够近似"实现（用于 pre_seg 的纯符号判定与 cut5 小数点规则）。
// 说明：完整的 Unicode 类别表不在本模块范围，这里覆盖 Latin/CJK/日文假名/韩文/希腊/西里尔/数字。
bool is_word_codepoint(char32_t cp) noexcept;

}  // namespace gsv::utf8
