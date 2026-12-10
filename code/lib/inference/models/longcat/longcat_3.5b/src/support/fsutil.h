#pragma once
// 路径工具（库内部）：全部以 UTF-8 string 表示，内部用 Win32 宽字符 API，避免 ANSI 代码页乱码。
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>

namespace tvlib::detail {

// UTF-8 → std::filesystem::path。
// 注意：fs::path(std::string) 会按 ANSI(GBK) 解读，中文路径必须走这个函数。
std::filesystem::path to_path(std::string_view utf8);

std::string path_parent(const std::string& p);
bool is_directory(const std::string& p);
bool ensure_directory(const std::string& p);

} // namespace tvlib::detail
