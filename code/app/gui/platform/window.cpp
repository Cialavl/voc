module;
#define GLFW_INCLUDE_NONE
#define GLFW_EXPOSE_NATIVE_WIN32
#include <GLFW/glfw3.h>
#include <GLFW/glfw3native.h>
#include <dwmapi.h>

module voc.gui.platform;
import std;
import voc.foundation.text;

extern "C++" {
namespace voc::ui {
namespace {
HWND g_native_window = nullptr;

COLORREF to_colorref(unsigned r, unsigned g, unsigned b) {
	return static_cast<COLORREF>(r | (g << 8) | (b << 16));
}
} // namespace

void set_native_window(std::uintptr_t handle) { g_native_window = reinterpret_cast<HWND>(handle); }

bool main_window_has_pointer() {
	POINT cursor{};
	RECT bounds{};
	return g_native_window && GetForegroundWindow() == g_native_window &&
		GetCursorPos(&cursor) && ScreenToClient(g_native_window, &cursor) &&
		GetClientRect(g_native_window, &bounds) && PtInRect(&bounds, cursor);
}

void set_native_window_title(const char* utf8_title) {
	if (g_native_window != nullptr && utf8_title != nullptr) SetWindowTextW(g_native_window, utf8_to_wide(utf8_title).c_str());
}

void apply_native_window_theme(bool light_theme) {
	const HWND hwnd = g_native_window;
	if (hwnd == nullptr) return;
	// Windows 11：标题栏/边框/文字跟随应用主题；旧系统忽略这些属性（返回失败无副作用）
	const BOOL dark = light_theme ? FALSE : TRUE;
	DwmSetWindowAttribute(hwnd, 20 /* DWMWA_USE_IMMERSIVE_DARK_MODE */, &dark, sizeof(dark));
	const COLORREF caption = light_theme ? to_colorref(0xF8, 0xFA, 0xF7) : to_colorref(0x16, 0x22, 0x26);
	DwmSetWindowAttribute(hwnd, 35 /* DWMWA_CAPTION_COLOR */, &caption, sizeof(caption));
	const COLORREF border = light_theme ? to_colorref(0xDC, 0xDC, 0xE4) : to_colorref(0x2A, 0x2A, 0x33);
	DwmSetWindowAttribute(hwnd, 34 /* DWMWA_BORDER_COLOR */, &border, sizeof(border));
	const COLORREF text = light_theme ? to_colorref(0x1F, 0x1F, 0x26) : to_colorref(0xE8, 0xE8, 0xEE);
	DwmSetWindowAttribute(hwnd, 36 /* DWMWA_TEXT_COLOR */, &text, sizeof(text));
	SetWindowPos(hwnd, nullptr, 0, 0, 0, 0,
		SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED);
}

// 程序化窗口图标：圆角渐变方块 + 五根波形柱（不依赖外部图片资源）
void apply_window_icon() {
	// GLFW 负责图标缩放和 HICON 生命周期。只操作与 MKUI 主窗口对应的上下文。
	auto* handle = glfwGetCurrentContext();
	if (!handle || glfwGetWin32Window(handle) != g_native_window) return;
	constexpr int N = 64;
	std::vector<unsigned char> px(static_cast<std::size_t>(N) * N * 4);
	auto put = [&](int x, int y, float r, float g, float b, float a) {
		unsigned char* p = &px[(static_cast<std::size_t>(y) * N + x) * 4];
		p[0] = static_cast<unsigned char>(std::clamp(r, 0.0f, 1.0f) * 255.0f);
		p[1] = static_cast<unsigned char>(std::clamp(g, 0.0f, 1.0f) * 255.0f);
		p[2] = static_cast<unsigned char>(std::clamp(b, 0.0f, 1.0f) * 255.0f);
		p[3] = static_cast<unsigned char>(std::clamp(a, 0.0f, 1.0f) * 255.0f);
	};
	const float radius = 15.0f;
	for (int y = 0; y < N; ++y) {
		for (int x = 0; x < N; ++x) {
			const float cx = static_cast<float>(x) + 0.5f;
			const float cy = static_cast<float>(y) + 0.5f;
			// 圆角矩形覆盖率（简单的 1px 抗锯齿）
			const float dx = std::max(radius - cx, cx - (N - radius));
			const float dy = std::max(radius - cy, cy - (N - radius));
			float cover = 1.0f;
			if (dx > 0.0f && dy > 0.0f) {
				const float d = std::sqrt(dx * dx + dy * dy);
				cover = std::clamp(radius - d + 0.5f, 0.0f, 1.0f);
			}
			const float t = cy / N;
			const float r = 0.03f;
            const float g = 0.51f - 0.11f * t;
            const float b = 0.44f - 0.10f * t;
			// 顶部高光
			const float gloss = std::clamp(1.0f - cy / (N * 0.55f), 0.0f, 1.0f) * 0.10f;
			put(x, y, r + gloss, g + gloss, b, cover);
		}
	}
	// 波形柱
	const float bars[5] = {0.36f, 0.62f, 0.95f, 0.55f, 0.32f};
	for (int i = 0; i < 5; ++i) {
		const float bx = (0.24f + 0.13f * static_cast<float>(i)) * N;
		const float bh = bars[i] * N * 0.30f;
		const float bw = N * 0.065f;
		for (int y = 0; y < N; ++y) {
			for (int x = 0; x < N; ++x) {
				if (std::fabs(static_cast<float>(x) + 0.5f - bx) > bw * 0.5f) continue;
				if (std::fabs(static_cast<float>(y) + 0.5f - N * 0.5f) > bh) continue;
				put(x, y, 1.0f, 1.0f, 1.0f, 1.0f);
			}
		}
	}
	GLFWimage image{};
	image.width = N;
	image.height = N;
	image.pixels = px.data();
	glfwSetWindowIcon(handle, 1, &image);
}

} // namespace voc::ui
} // extern "C++"
