export module rvc.core;
import std;

export extern "C++" {

namespace rvc {

/// 引擎版本字符串（由 CMake 注入，形如 "0.1.0"）。
std::string_view version() noexcept;

/// LibTorch 版本与构建类型的单行摘要，用于日志与自检。
std::string build_summary();

}  // namespace rvc

namespace rvc::core {

// Use case-insensitive names on Windows when reserving outputs in a batch.
struct OutputPathLess {
    bool operator()(const std::filesystem::path& left, const std::filesystem::path& right) const;
};

} // namespace rvc::core

namespace rvc::core {

/// UTF-8 字符串 → std::filesystem::path。
///
/// Windows 上 std::filesystem::path(std::string) 会按当前 ANSI 代码页（如 GBK）解释，
/// 中文/日文等非 ANSI 路径会变成乱码或打不开；这里统一用 UTF-16 中转。
/// 空字符串返回空 path。
std::filesystem::path utf8_path(std::string_view text);

}  // namespace rvc::core

}
