// ============================================================================
// gsv_cpp —— src/core/log.hpp
//
// 统一日志前缀（全部 ASCII，规避 Windows 控制台代码页问题）：
//   [stage]  阶段开始/进度（缩进 2 空格）
//   [ OK ]   单项通过
//   [FAIL]   单项失败
//   [warn]   警告（不中断）
//   [error]  错误（写 stderr）
// 所有函数都是模板 + std::format_string，用法同 std::println。
// ============================================================================
#pragma once

#include <format>
#include <print>
#include <string>
#include <string_view>
#include <utility>

namespace gsv::log {

// 段标题：前后各留一个空行
inline void section(std::string_view title) {
    std::println("");
    std::println("== {} ==", title);
}

inline void blank() { std::println(); }

// 缩进信息行（"        ..."）
template <typename... Args>
void info(std::format_string<Args...> fmt, Args&&... args) {
    std::print("      ");
    std::println(fmt, std::forward<Args>(args)...);
}

// 关键行，不缩进
template <typename... Args>
void plain(std::format_string<Args...> fmt, Args&&... args) {
    std::println(fmt, std::forward<Args>(args)...);
}

template <typename... Args>
void ok(std::format_string<Args...> fmt, Args&&... args) {
    std::print("[ OK ] ");
    std::println(fmt, std::forward<Args>(args)...);
}

template <typename... Args>
void fail(std::format_string<Args...> fmt, Args&&... args) {
    std::print("[FAIL] ");
    std::println(fmt, std::forward<Args>(args)...);
}

template <typename... Args>
void warn(std::format_string<Args...> fmt, Args&&... args) {
    std::print("[warn] ");
    std::println(fmt, std::forward<Args>(args)...);
}

template <typename... Args>
void error(std::format_string<Args...> fmt, Args&&... args) {
    std::print(stderr, "[error] ");
    std::println(stderr, fmt, std::forward<Args>(args)...);
}

}  // namespace gsv::log
