module;
// 声匠 · 音色克隆工作台 —— mkui（ImGui + GLFW + OpenGL3）桌面应用。
//
// 结构：DesktopApp（状态/流程）→ Shell（顶栏/侧栏/内容/状态栏）→ Pages（六个页面）
//       推理引擎（backend/models/torch/longcat/longcat_3.5b）编译进本进程，后台线程 + 事件队列回传进度与日志。
//
// 本文件只做进程级装配：初始化 DesktopApp / 字形 / 主题 → 建窗 → 挂载 Shell → 跑引擎循环。
// 窗口级注册（全局快捷键 / 文件对话框轮询 / 系统文件拖入 / 主题字号钩子）全部在
// Shell::setup(Mk::UiContext&)，由 MainWindow::setContent 在控件树初始化阶段调用。

#include <windows.h>
#include <commctrl.h>
#include <GL/gl.h>


module voc.gui.application;
import std;
import mkui;
import voc.gui.desktop_state;
import voc.gui.platform;
import voc.gui.shell;
import voc.gui.annotation_window;
import voc.gui.theme;
import voc.workflows;

import voc.foundation.paths;

namespace voc::ui {
namespace {
constexpr UINT kRvcTrainingCompleted = WM_APP + 1;
constexpr UINT_PTR kRvcTrainingSubclass = 1;

LRESULT CALLBACK on_rvc_training_completed(HWND window, UINT message, WPARAM wparam, LPARAM lparam,
                                           UINT_PTR, DWORD_PTR context) {
	if (message == kRvcTrainingCompleted) {
		auto& app = *reinterpret_cast<DesktopApp*>(context);
		// 消息循环在窗口最小化时仍运行，可以先更新状态，等窗口恢复时显示提示。
		app.poll_rvc_train();
		InvalidateRect(window, nullptr, FALSE);
		return 0;
	}
	return DefSubclassProc(window, message, wparam, lparam);
}

} // namespace
} // namespace voc::ui

namespace {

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
	const auto hwnd = reinterpret_cast<HWND>(window.nativeWindowHandle());
	if (!hwnd || !window.visible() || IsIconic(hwnd)) return false;
	// render() 已提交当前窗口的前缓冲，核对 WGL 上下文再读取。
	const HDC dc = wglGetCurrentDC();
	RECT client{};
	if (!dc || WindowFromDC(dc) != hwnd || !GetClientRect(hwnd, &client)) return false;
	const int w = client.right - client.left;
	const int h = client.bottom - client.top;
	if (w <= 0 || h <= 0) return false;
	std::vector<unsigned char> px(static_cast<std::size_t>(w) * h * 3);
	glPixelStorei(GL_PACK_ALIGNMENT, 1);
	glReadBuffer(GL_FRONT);
	glReadPixels(0, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE, px.data());
	return glGetError() == GL_NO_ERROR && write_bmp24(path, w, h, px);
}

} // namespace

int voc::ui::run_application() {
	SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
	voc::DesktopApp app;
	app.init([&app] { app.apply_startup_test_options(); });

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
	voc::ui::set_native_window(window.nativeWindowHandle());
	voc::ui::apply_native_window_theme(app.cfg.light_theme);
	voc::ui::apply_window_icon();
	const std::string layout_path = voc::path_join(voc::path_parent(app.cfg.settings_path()), "layout.txt");
	voc::ensure_directory(voc::path_parent(layout_path));
	window.loadLayout(voc::path_exists(layout_path) ? layout_path : voc::path_join(app.cfg.root, "out/gui/layout.txt"));   // 记住上次的窗口位置/尺寸（无存档/坏存档时 mkui 会居中到主显示器工作区）
	const auto hwnd = reinterpret_cast<HWND>(window.nativeWindowHandle());
	const bool completion_messages = hwnd && SetWindowSubclass(hwnd, on_rvc_training_completed,
		kRvcTrainingSubclass, reinterpret_cast<DWORD_PTR>(&app));
	if (completion_messages) {
		app.rvc_train_runner.set_completion_signal([hwnd]() noexcept {
			PostMessageW(hwnd, kRvcTrainingCompleted, 0, 0);
		});
	}
	// 布局保存必须在窗口销毁前：X 按钮 / requestClose / 程序退出都会经 mkui 的 close() 回调这里，
	// 此时 glfw 句柄仍然有效；不要放在 run() 之后（那时窗口已销毁，只能写出全 0 坏布局）。
	window.onClose([&window, &layout_path, &app, hwnd, completion_messages] {
		if (completion_messages) {
			app.rvc_train_runner.set_completion_signal({});
			RemoveWindowSubclass(hwnd, on_rvc_training_completed, kRvcTrainingSubclass);
		}
		window.saveLayout(layout_path);
		voc::ui::set_native_window(0);
	});

	// 挂载界面：控件树 setup/ready + 中央视图挂载。
	// 窗口级注册（快捷键 / 文件对话框轮询 / 文件拖入 / 主题字号钩子）在 Shell::setup(ctx) 里完成。
	voc::ui::Shell shell(app);
	window.setContent(shell);
	voc::ui::configure_locale_font(window);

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
		app.pending_autorun = true;   // 模型加载完成后由 DesktopApp::poll() 自动开始生成
	}

	// —— 自测抓帧：VOC_GUI_SELFTEST=<目录>，逐页 + 帮助弹窗截图后退出 ——
	if (const char* selftest_dir = std::getenv("VOC_GUI_SELFTEST")) {
		const std::string dir = selftest_dir;
		bool frames_ok = !dir.empty() && voc::ensure_directory(dir);
		if (!frames_ok) std::cerr << "[voc] cannot create GUI screenshot directory\n";
		window.show();
		auto shot = [&window, &dir, &frames_ok](const std::string& name) {
			for (int i = 0; i < 6; ++i) {
				Mk::wg2::backend::PollEvents();
				if (window.shouldClose()) { frames_ok = false; return; }
				window.render();
			}
			if (dir.empty() || !capture_frame(window, voc::path_join(dir, name + ".bmp"))) {
				std::cerr << "[voc] GUI screenshot failed: " << name << '\n';
				frames_ok = false;
			}
		};
        const auto until = [&window](auto finished, std::chrono::seconds timeout) {
            const auto deadline = std::chrono::steady_clock::now() + timeout;
            // 手动 render 不派发窗口消息。长音频推理期间也要响应移动、取消和关闭。
            while (!finished() && std::chrono::steady_clock::now() < deadline) {
                Mk::wg2::backend::WaitEventsTimeout(.025);
                if (window.shouldClose()) return false;
                window.render();
            }
            return finished();
        };
        bool passed = until([&] { return app.catalog_ready(); }, std::chrono::seconds(20));
        if (const auto* manifest = std::getenv("VOC_GUI_ANNOTATION_LIST")) {
            auto& editor = shell.pages.gsv.annotation_panel;
            editor.open_review(manifest);
            app.page = 8;
            window.render();
            app.page = 0;
            window.render();
            const bool opened = until([] { return exercise_annotation_window(); }, std::chrono::seconds(10));
            const bool saved = opened && until([&] {
                editor.poll({});
                return voc::path_exists(editor.saved_manifest());
            }, std::chrono::seconds(10));
            passed = passed && opened && saved && IsWindowEnabled(hwnd);
        }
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
        if (std::getenv("VOC_SLICE_WORKBENCH_CHECK")) {
            app.page = 5;
            app.craft_tab_index = 0;
            auto& editor = shell.pages.workshop.editor;
            // 真实对齐需等待模型与逐段复核，导入既有工程只需等待解码。
            const bool analyze = std::getenv("VOC_SLICE_WORKBENCH_AUTORUN") != nullptr;
            const auto ready = [&] {
                return editor.can_edit && editor.project.valid() && !editor.project.cuts.empty() &&
                       (!analyze || (editor.autorun_started && !editor.was_analyzing));
            };
            const bool completed = until([&] { return ready() || !editor.last_error.empty() ||
                    (analyze && editor.autorun_started && editor.can_edit && !editor.was_analyzing &&
                     !editor.audio_loading && !editor.preprocess_running && !editor.asr_running); },
                std::chrono::seconds(analyze ? 600 : 30));
            const bool ok = completed && ready() && editor.check_timeline(dir);
            passed = passed && ok;
            if (ok) {
                auto& controls = editor.root.at<Mk::wg2::Id("swSheet")>().card.child;
                controls.at<Mk::wg2::Id("swReview")>().at<Mk::wg2::Id("adjust")>().onClick();
                shot("page5-adjust");
                controls.at<Mk::wg2::Id("swEdit")>().at<Mk::wg2::Id("discard")>().onClick();
            } else std::cerr << "[voc] slice timeline checks failed: " << editor.last_error << '\n';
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
