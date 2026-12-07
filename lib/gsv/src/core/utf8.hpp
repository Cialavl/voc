// ============================================================================
// gsv_cpp —— src/core/utf8.hpp
//
// Windows 上的「窄/宽字符」边界集中在这一层：
//   * 本工程内部一律用 std::string(UTF-8) 传递用户输入的路径文本；
//   * 落到 std::filesystem::path 时用 to_path()（MultiByteToWideChar，CP_UTF8）；
//   * 打印路径用 to_utf8()；
//   * 只有第三方库的「窄 char* 文件名」API 才用 to_ansi()（CP_ACP）。
//
// 为什么不能 fs::path(std::string)：MSVC 的 path 构造函数会把 std::string 当作
// 当前 ANSI 代码页解释，UTF-8 中文路径会直接抛 system_error。
// ============================================================================
#pragma once

#include <filesystem>
#include <string>
#include <string_view>

namespace gsv::utf8 {

// UTF-8 文本 -> std::filesystem::path（Windows 内部为宽字符，路径可含中文）
std::filesystem::path to_path(std::string_view text);
std::filesystem::path to_path(const char* text);
std::filesystem::path to_path(const std::string& text);

// std::filesystem::path -> UTF-8（日志 / 报错信息用，保证控制台可打印）
std::string to_utf8(const std::filesystem::path& path);

// std::filesystem::path -> 当前 ANSI 代码页窄字符串。
// 仅用于 libtorch 的窄路径 API：torch::jit::load(const std::string& filename)、
// torch::serialize::InputArchive::load_from(const std::string&) 内部用
// std::ifstream(std::string) 打开文件，MSVC 按 ANSI 代码页解释这些字节，
// 所以这里必须转 CP_ACP 而不是 UTF-8（纯 ASCII 路径两者完全相同）。
std::string to_ansi(const std::filesystem::path& path);

}  // namespace gsv::utf8
