#pragma once

#include <string>
#include <string_view>

namespace rvc {

/// 引擎版本字符串（由 CMake 注入，形如 "0.1.0"）。
std::string_view version() noexcept;

/// LibTorch 版本与构建类型的单行摘要，用于日志与自检。
std::string build_summary();

}  // namespace rvc
