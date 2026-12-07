#pragma once

#include <filesystem>
#include <string_view>

namespace rvc::core {

/// UTF-8 字符串 → std::filesystem::path。
///
/// Windows 上 std::filesystem::path(std::string) 会按当前 ANSI 代码页（如 GBK）解释，
/// 中文/日文等非 ANSI 路径会变成乱码或打不开；这里统一用 UTF-16 中转。
/// 空字符串返回空 path。
std::filesystem::path utf8_path(std::string_view text);

}  // namespace rvc::core
