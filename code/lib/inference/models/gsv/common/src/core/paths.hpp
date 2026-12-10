// ============================================================================
// gsv_cpp —— src/core/paths.hpp
// 可执行文件定位与默认目录解析（不依赖当前工作目录，方便双击/从任意目录运行）
// ============================================================================
#pragma once

#include <filesystem>
#include <string_view>

namespace gsv::core {

// 当前进程 exe 的完整路径（GetModuleFileNameW）
std::filesystem::path executable_path();
std::filesystem::path executable_dir();

// Accept a path pasted from Explorer or a source-project dataset manifest.
std::filesystem::path clean_input_path(const std::filesystem::path& raw);

// 从 exe 目录向上最多 6 层找工程根（同时含 CMakeLists.txt 与 out/models）；
// 找不到时退化为「只含 CMakeLists.txt」；再找不到返回 exe 目录。
std::filesystem::path project_root();

// 默认模型目录：<project_root>/out/models/<version>；
// 若不存在则尝试 <cwd>/out/models/<version>；都不存在时返回前者（由调用方报错）。
std::filesystem::path default_models_dir(std::string_view version = "v5turbo");

// 用户给的相对输出路径 -> 绝对路径（相对当前工作目录）
std::filesystem::path resolve_output_path(const std::filesystem::path& raw);

}  // namespace gsv::core
