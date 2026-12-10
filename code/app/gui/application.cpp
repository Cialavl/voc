module;
// 声匠 · 音色克隆工作台 —— mkui（ImGui + GLFW + OpenGL3）桌面应用。
//
// 结构：App（状态/流程）→ Shell（顶栏/侧栏/内容/状态栏）→ Pages（六个页面）
//       推理引擎（lib/tvlib）编译进本进程，后台线程 + 事件队列回传进度与日志。
//
// 本文件只做进程级装配：初始化 App / 字形 / 主题 → 建窗 → 挂载 Shell → 跑引擎循环。
// 窗口级注册（全局快捷键 / 文件对话框轮询 / 系统文件拖入 / 主题字号钩子）全部在
// Shell::setup(Mk::UiContext&)，由 MainWindow::setContent 在控件树初始化阶段调用。
#include "lib/workflows/application.h"
#include "lib/foundation/paths/fsutil.h"
#include "lib/foundation/text/text.h"
#include "app/gui/platform/dialog_service.h"
#include "app/gui/theme/glyphs.h"
#include "app/gui/pages/gsv/gsv_i18n.h"
#include "app/gui/shell/shell.h"
#include "app/gui/theme/theme.h"

#include <Mainwindow.h>
#include <imgui_mk/ui/wg2/font.h>
#include <imgui_mk/ui/wg2/style.h>

#include <glad/glad.h>
#include <GLFW/glfw3.h>
#define GLFW_EXPOSE_NATIVE_WIN32
#include <GLFW/glfw3native.h>
#include <dwmapi.h>
#include <windows.h>
#include <shellapi.h>

#include "app/gui/platform/native_theme.h"

#include <io.h>

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

module voc.gui.application;

namespace voc::ui {
namespace {
GLFWwindow* g_native_window = nullptr;

COLORREF to_colorref(unsigned r, unsigned g, unsigned b) {
	return static_cast<COLORREF>(r | (g << 8) | (b << 16));
}
} // namespace

void set_native_window(void* glfw_window) { g_native_window = static_cast<GLFWwindow*>(glfw_window); }

void set_native_window_title(const char* utf8_title) {
	if (g_native_window != nullptr && utf8_title != nullptr) glfwSetWindowTitle(g_native_window, utf8_title);
}

void apply_native_window_theme(bool light_theme) {
	if (g_native_window == nullptr) return;
	const HWND hwnd = glfwGetWin32Window(g_native_window);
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

} // namespace voc::ui

namespace {

void configure_locale_font(Mk::MainWindow<Mk::window>& window) {
    const auto locale = voc::ui::gsv_ui_language();
    if (locale != "ko_KR" && locale != "ja_JP") return;
    wchar_t path[MAX_PATH]{};
    const auto length = GetWindowsDirectoryW(path, MAX_PATH);
    if (!length || length >= MAX_PATH) return;
    const auto directory = std::filesystem::path(path) / L"Fonts";
    const auto fallback = directory / (locale == "ko_KR" ? L"malgun.ttf" : L"msgothic.ttc");
    const auto primary = directory / L"msyh.ttc";
    if (!std::filesystem::is_regular_file(primary) || !std::filesystem::is_regular_file(fallback)) return;
    auto font = Mk::wg2::defaultFont();
    if (!font || !font->OwnerAtlas) {
        window.render();
        font = Mk::wg2::defaultFont();
    }
    if (!font || !font->OwnerAtlas) return;
    window.setFontLoader([atlas=font->OwnerAtlas, primary=primary.u8string(), fallback=fallback.u8string()](float px) {
        ImFontConfig config;
        config.OversampleH = config.OversampleV = 1;
        config.PixelSnapH = true;
        const auto ranges = Mk::wg2::fontGlyphRanges();
        if (!atlas->AddFontFromFileTTF(reinterpret_cast<const char*>(primary.c_str()),px,&config,ranges)) return false;
        config.MergeMode = true;
        return atlas->AddFontFromFileTTF(reinterpret_cast<const char*>(fallback.c_str()),px,&config,ranges) != nullptr;
    });
}

// 程序化窗口图标：圆角渐变方块 + 五根波形柱（不依赖外部图片资源）
void apply_window_icon(GLFWwindow* handle) {
	if (!handle) return;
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

// ============ 自测抓帧（VOC_GUI_SELFTEST=<目录>） ============
// 逐页渲染若干帧后 glReadPixels 存 24bit BMP，供无交互环境下的界面回归检查。
bool write_bmp24(const std::string& path, int w, int h, const std::vector<unsigned char>& rgb) {
	std::ofstream out(voc::to_path(path), std::ios::binary);
	if (!out) return false;
	const int rowSize = ((w * 3 + 3) / 4) * 4;
	const int dataSize = rowSize * h;
	const int fileSize = 54 + dataSize;
	unsigned char hdr[54] = {};
	hdr[0] = 'B'; hdr[1] = 'M';
	std::memcpy(&hdr[2], &fileSize, 4);
	const int off = 54; std::memcpy(&hdr[10], &off, 4);
	const int biSize = 40; std::memcpy(&hdr[14], &biSize, 4);
	std::memcpy(&hdr[18], &w, 4);
	std::memcpy(&hdr[22], &h, 4);
	hdr[26] = 1; hdr[28] = 24;
	std::memcpy(&hdr[34], &dataSize, 4);
	out.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
	std::vector<unsigned char> row(static_cast<std::size_t>(rowSize), 0);
	for (int y = 0; y < h; ++y) {
		for (int x = 0; x < w; ++x) {
			const unsigned char* src = &rgb[(static_cast<std::size_t>(y) * w + x) * 3];
			row[x * 3 + 0] = src[2];   // BGR
			row[x * 3 + 1] = src[1];
			row[x * 3 + 2] = src[0];
		}
		out.write(reinterpret_cast<const char*>(row.data()), rowSize);
	}
	out.close();
	return static_cast<bool>(out);
}

bool capture_frame(Mk::MainWindow<Mk::window>& window, const std::string& path) {
	auto* handle = window.getHandle();
	if (!handle || !window.visible()) return false;
	int w = 0, h = 0;
	glfwGetFramebufferSize(handle, &w, &h);
	if (w <= 0 || h <= 0) return false;
	std::vector<unsigned char> px(static_cast<std::size_t>(w) * h * 3);
	glfwMakeContextCurrent(handle);
	if (glfwGetCurrentContext() != handle) return false;
	glPixelStorei(GL_PACK_ALIGNMENT, 1);
	glReadBuffer(GL_FRONT);
	glReadPixels(0, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE, px.data());
	return glGetError() == GL_NO_ERROR && write_bmp24(path, w, h, px);
}

} // namespace

int voc::ui::run_application() {
	SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);

	voc::App app;
	app.init();

	// —— 实时变声 headless 自测：VOC_REALTIME_SELFTEST=1 ——
	// 不创建窗口（无需 GL）；打印设备枚举 / TorchGate 数值自检 / 实时引擎合成自检 /
	// 默认设备双工 N 秒（VOC_REALTIME_SELFTEST_SECONDS，默认 5）；无设备/无权限按约定跳过并 exit 0。
	if (std::getenv("VOC_REALTIME_SELFTEST") != nullptr) {
		const int code = app.run_realtime_selftest();
		app.shutdown();
		return code;
	}

	// 字形：界面用字 + 音色名词条 + 常用符号（在窗口创建/换字号前登记）
	Mk::wg2::setExtraGlyphs(voc::ui::kGlyphs);
	voc::ui::set_palette_for(app.cfg.light_theme);

	Mk::wg2::setDefaultTheme(Mk::wg2::scaledForMonitor(
		voc::ui::make_theme(app.cfg.light_theme, voc::ui::kDesignFontSize * app.cfg.font_scale)));

	Mk::MainWindow<Mk::window> window("声匠 · 音色克隆工作台");
	window.setVsync(true);   // 垂直同步：避免空转把 CPU/GPU 打满（替代 glfwSwapInterval）
	voc::ui::set_native_window(window.getHandle());
	voc::ui::apply_native_window_theme(app.cfg.light_theme);
	apply_window_icon(window.getHandle());
	const std::string layout_path = voc::path_join(voc::path_parent(app.cfg.settings_path()), "layout.txt");
	window.loadLayout(layout_path);   // 记住上次的窗口位置/尺寸（无存档/坏存档时 mkui 会居中到主显示器工作区）
	// 布局保存必须在窗口销毁前：X 按钮 / requestClose / 程序退出都会经 mkui 的 close() 回调这里，
	// 此时 glfw 句柄仍然有效；不要放在 run() 之后（那时窗口已销毁，只能写出全 0 坏布局）。
	window.onClose([&window, &layout_path] { window.saveLayout(layout_path); });

	// 挂载界面：控件树 setup/ready + 中央视图挂载。
	// 窗口级注册（快捷键 / 文件对话框轮询 / 文件拖入 / 主题字号钩子）在 Shell::setup(ctx) 里完成。
	voc::ui::Shell shell(app);
	window.setContent(shell);
	configure_locale_font(window);

	// —— 冒烟测试钩子（无界面自动化用，正常使用不设置）——
	//   VOC_GUI_START_PAGE=0..9  启动页（6 = 变声，7 = 训练，8 = 语音合成，9 = 实时变声）
	//   VOC_GUI_THEME=light|dark 启动主题
	//   VOC_GUI_AUTORUN=1        启动后先加载模型，再自动用示例台词生成一次
	if (const char* page = std::getenv("VOC_GUI_START_PAGE")) {
		const int v = std::atoi(page);
		if (v == 10) { app.page = 5; app.craft_tab_index = 0; }       // 旧：语音切片
		else if (v == 5) { app.page = 5; app.craft_tab_index = 1; }   // 旧：音色工厂
		else if (v >= 0 && v <= 9) app.page = v;
	}
	if (const char* theme = std::getenv("VOC_GUI_THEME")) {
		app.cfg.light_theme = std::string(theme) == "light";
		voc::ui::set_palette_for(app.cfg.light_theme);
		window.setTheme(voc::ui::make_theme(app.cfg.light_theme, window.fontSize()));
		voc::ui::apply_native_window_theme(app.cfg.light_theme);
	}
	if (std::getenv("VOC_GUI_AUTORUN")) {
		app.script = "那天在钟塔下听见的风声，至今还留在耳边。如果时间真的可以倒流，我想我们会选择再次相遇吧。";
		app.pending_autorun = true;   // 模型加载完成后由 App::poll() 自动开始生成
	}

	// —— 自测抓帧：VOC_GUI_SELFTEST=<目录>，逐页 + 帮助弹窗截图后退出 ——
	if (const char* selftest_dir = std::getenv("VOC_GUI_SELFTEST")) {
		const std::string dir = selftest_dir;
		bool frames_ok = !dir.empty() && voc::ensure_directory(dir);
		if (!frames_ok) std::fprintf(stderr, "[voc] cannot create GUI screenshot directory\n");
		window.show();
		auto shot = [&window, &dir, &frames_ok](const std::string& name) {
			for (int i = 0; i < 6; ++i) window.render();   // 多帧：字体/布局/动画稳定
			if (dir.empty() || !capture_frame(window, voc::path_join(dir, name + ".bmp"))) {
				std::fprintf(stderr, "[voc] GUI screenshot failed: %s\n", name.c_str());
				frames_ok = false;
			}
		};
        const auto until = [&window](auto finished, std::chrono::seconds timeout) {
            const auto deadline = std::chrono::steady_clock::now() + timeout;
            while (!finished() && std::chrono::steady_clock::now() < deadline) window.render();
            return finished();
        };
        bool passed = until([&] { return app.catalog_ready(); }, std::chrono::seconds(20));
        if (std::getenv("VOC_GSV_AUTORUN")) {
            until([&] { return app.gsv.done || app.gsv.failed; }, std::chrono::seconds(150));
            passed = passed && app.gsv.done;
        }
        if (std::getenv("VOC_RVC_AUTORUN")) {
            until([&] { return app.rvc.done || app.rvc.failed; }, std::chrono::seconds(120));
            passed = passed && app.rvc.done;
        }
        if (std::getenv("VOC_REALTIME_AUTORUN")) {
            until([&] { return app.realtime.ready || app.realtime.failed; }, std::chrono::seconds(60));
            passed = passed && app.realtime.ready;
        }
        if (std::getenv("VOC_SLICE_WORKBENCH_EXPORT_DIR")) {
            app.page = 5;
            app.craft_tab_index = 0;
            passed = until([&] { return shell.pages.workshop.editor.export_test_done; },
                std::chrono::seconds(20)) && passed;
        }
		for (int page = 0; page < 11; ++page) {
			if (page == 5) { app.page = 5; app.craft_tab_index = 0; }        // 工坊：语音切片
			else if (page == 10) { app.page = 5; app.craft_tab_index = 1; } // 工坊：音色工厂
			else app.page = page;
			shot("page" + std::to_string(page));
		}
        app.page = 0;
        shell.pages.studio.compact_view = 1;
        shot("page0-controls");
        shell.pages.studio.compact_view = 0;
        // 浅色主题（先拍，避免被帮助弹窗遮住）
		voc::ui::set_palette_for(true);
		window.setTheme(voc::ui::make_theme(true, window.fontSize()));
		app.page = 0;
		shot("page0-light");
		app.page = 4;
		shot("page4-light");
		voc::ui::set_palette_for(false);
		window.setTheme(voc::ui::make_theme(false, window.fontSize()));
		// 帮助弹窗（最后拍）
		app.page = 0;
		app.show_help = true;
		shot("help");
		window.requestClose();
		window.run();
		app.shutdown();
		return passed && frames_ok ? 0 : 2;
	}

	window.run();   // 布局已在 close 前通过 onClose 保存
	app.shutdown();
	return 0;
}
