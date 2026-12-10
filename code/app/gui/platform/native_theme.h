#pragma once
// 原生窗口外观（Windows 标题栏 / 边框跟随应用主题）
namespace voc::ui {
void set_native_window(void* glfw_window);   // 主窗口创建后登记一次（GLFWwindow*）
void apply_native_window_theme(bool light_theme);
void set_native_window_title(const char* utf8_title);   // 原生标题栏跟随「模块 › 页面」
} // namespace voc::ui
