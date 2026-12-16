module;
#include <windows.h>
#include <dwmapi.h>

module voc.gui.platform;
import std;

extern "C++" {
namespace voc::ui {
namespace {
COLORREF to_colorref(unsigned r, unsigned g, unsigned b) {
	return static_cast<COLORREF>(r | (g << 8) | (b << 16));
}
} // namespace

void report_window_error() {
	MessageBoxW(nullptr, L"无法启动工作台。请检查显卡驱动和 Vulkan 运行环境。", L"声匠", MB_OK | MB_ICONERROR);
}

WindowAppearance::~WindowAppearance() { bind(0); }

void WindowAppearance::bind(std::uintptr_t handle) {
	if (icon_) {
		const auto hwnd = reinterpret_cast<HWND>(handle_);
		SendMessageW(hwnd, WM_SETICON, ICON_SMALL, 0);
		SendMessageW(hwnd, WM_SETICON, ICON_BIG, 0);
		DestroyIcon(reinterpret_cast<HICON>(std::exchange(icon_, 0)));
	}
	handle_ = handle;
	if (handle_) apply_icon();
}

bool WindowAppearance::has_pointer() const {
	const auto hwnd = reinterpret_cast<HWND>(handle_);
	POINT cursor{};
	RECT bounds{};
	return hwnd && GetForegroundWindow() == hwnd &&
		GetCursorPos(&cursor) && ScreenToClient(hwnd, &cursor) &&
		GetClientRect(hwnd, &bounds) && PtInRect(&bounds, cursor);
}

void WindowAppearance::apply_theme(bool light_theme) const {
	const auto hwnd = reinterpret_cast<HWND>(handle_);
	if (hwnd == nullptr) return;
	// Windows 11：标题栏/边框/文字跟随应用主题；旧系统忽略这些属性（返回失败无副作用）
	const BOOL dark = light_theme ? FALSE : TRUE;
	DwmSetWindowAttribute(hwnd, 20 /* DWMWA_USE_IMMERSIVE_DARK_MODE */, &dark, sizeof(dark));
	const COLORREF caption = light_theme ? to_colorref(0xFA, 0xFB, 0xFF) : to_colorref(0x15, 0x18, 0x24);
	DwmSetWindowAttribute(hwnd, 35 /* DWMWA_CAPTION_COLOR */, &caption, sizeof(caption));
	const COLORREF border = light_theme ? to_colorref(0xDC, 0xDC, 0xE4) : to_colorref(0x2A, 0x2A, 0x33);
	DwmSetWindowAttribute(hwnd, 34 /* DWMWA_BORDER_COLOR */, &border, sizeof(border));
	const COLORREF text = light_theme ? to_colorref(0x1F, 0x1F, 0x26) : to_colorref(0xE8, 0xE8, 0xEE);
	DwmSetWindowAttribute(hwnd, 36 /* DWMWA_TEXT_COLOR */, &text, sizeof(text));
	SetWindowPos(hwnd, nullptr, 0, 0, 0, 0,
		SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED);
}

// 程序化窗口图标：圆角渐变方块 + 五根波形柱（不依赖外部图片资源）
void WindowAppearance::apply_icon() {
	const auto hwnd = reinterpret_cast<HWND>(handle_);
	constexpr int N = 64;
	// Win32 图标使用自上而下的预乘 BGRA，独立于 MKUI 的渲染上下文。
	BITMAPINFO info{};
	info.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
	info.bmiHeader.biWidth = N;
	info.bmiHeader.biHeight = -N;
	info.bmiHeader.biPlanes = 1;
	info.bmiHeader.biBitCount = 32;
	info.bmiHeader.biCompression = BI_RGB;
	void* pixels = nullptr;
	const auto color = CreateDIBSection(nullptr, &info, DIB_RGB_COLORS, &pixels, nullptr, 0);
	if (!color) return;
	auto put = [pixels](int x, int y, float r, float g, float b, float a) {
		auto* p = static_cast<unsigned char*>(pixels) + (y * N + x) * 4;
		p[0] = static_cast<unsigned char>(b * a * 255.0f);
		p[1] = static_cast<unsigned char>(g * a * 255.0f);
		p[2] = static_cast<unsigned char>(r * a * 255.0f);
		p[3] = static_cast<unsigned char>(a * 255.0f);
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
			const float r = 0.49f - 0.17f * t;
			const float g = 0.37f - 0.15f * t;
			const float b = 0.96f - 0.18f * t;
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
	const std::array<unsigned char, N * N / 8> mask_bits{};
	const auto mask = CreateBitmap(N, N, 1, 1, mask_bits.data());
	if (mask) {
		ICONINFO icon{TRUE, 0, 0, mask, color};
		icon_ = reinterpret_cast<std::uintptr_t>(CreateIconIndirect(&icon));
		DeleteObject(mask);
	}
	DeleteObject(color);
	if (icon_) {
		SendMessageW(hwnd, WM_SETICON, ICON_BIG, static_cast<LPARAM>(icon_));
		SendMessageW(hwnd, WM_SETICON, ICON_SMALL, static_cast<LPARAM>(icon_));
	}
}

} // namespace voc::ui
} // extern "C++"
