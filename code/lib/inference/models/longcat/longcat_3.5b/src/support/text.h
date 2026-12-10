#pragma once
// 文本工具（库内部）：UTF-8/GBK 互转、UTF-8 校验、文件读取、编码计数。
// 库内所有字符串一律 UTF-8；只有 Win32 API 边界才转 UTF-16。
#include <cstdint>
#include <string>
#include <string_view>

namespace tvlib::detail {

std::string trim_copy(std::string_view s);
bool is_valid_utf8(std::string_view s);
std::string gbk_to_utf8(std::string_view s);

std::string read_text_file(const std::string& path);   // BOM/UTF-8/GBK 自动识别

std::size_t utf8_count(std::string_view s);

std::wstring utf8_to_wide(std::string_view s);
std::string wide_to_utf8(std::wstring_view w);

} // namespace tvlib::detail
