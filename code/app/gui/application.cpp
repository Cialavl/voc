module;
// 窗口、任务通知与界面挂载由 MKUI 主循环驱动。
#include <windows.h>

module voc.gui.application;
import std;
import mkui;
import voc.gui.desktop_state;
import voc.gui.main_window;
import voc.gui.testing;
import voc.gui.theme;
import voc.workflows;
import voc.gui.platform;
import voc.gui.components;

namespace voc::ui {

int App::run() {
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    // R18：配置读取在后台完成；这里登记的回调会在配置应用后再次运行，确保环境变量
    // （起始页/主题/自检开关）不会被随后到达的 settings.ini 值覆盖。
    state_.init([this] {
        state_.apply_startup_test_options();
        apply_startup_options();
    });
    int result = 0;
    if (std::getenv("VOC_REALTIME_SELFTEST")) {
        // R18：无窗口自检依赖配置里的模型/设备路径；配置在后台加载，先等它就绪再跑。
        while (state_.config_loading()) {
            state_.poll(false);
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        result = state_.run_realtime_selftest();
    } else {
        try {
            open_main_window();
            apply_startup_options();
        } catch (const std::exception& error) {
            std::cerr << "[voc] MKUI window initialization failed: " << error.what() << '\n';
            if (main_) {
                main_->close();
                Mk::engine().run();
            }
            if (!std::getenv("VOC_GUI_SELFTEST"))
                MessageBoxW(nullptr, L"无法初始化工作台。请检查显卡驱动和 Vulkan 运行环境。", L"声匠", MB_OK | MB_ICONERROR);
            state_.shutdown();
            return 1;
        }
        if (const char* directory = std::getenv("VOC_GUI_SELFTEST")) {
            result = run_gui_checks(main_->weak(), state_, directory) ? 0 : 2;
        } else {
            main_->show();
            result = Mk::engine().run();
        }
    }
    state_.shutdown();
    return result;
}

void App::open_main_window() {
    const auto& cfg = state_.cfg;
    auto& defaults = Mk::engine().mainWindow();
    defaults.setExtraGlyphs(kGlyphs);
    set_palette_for(cfg.light_theme);
    defaults.setThemeForMonitor(make_theme(cfg.light_theme, kDesignFontSize * cfg.font_scale));
    const float dpi = mk::dpiScale();
    const auto [width, height] = Mk::workAreaSize(.75f, .80f,
        static_cast<int>(1440.f * dpi), static_cast<int>(880.f * dpi));
    main_.emplace(Mk::Floating{}.size(width, height), state_, annotation_);
    annotation_.bind_main(&*main_);
    auto finished = main_->endpoint<RvcTrainingFinished>();
    state_.rvc_train_runner.set_completion_signal([finished, id = main_->id()]() noexcept {
        if (!finished.post({}))
            std::cerr << "[voc] RVC training completion not queued for window " << id.slot << ':' << id.generation
                      << " (closed or queue full)\n";
    });
}

void App::apply_startup_options() {
    auto& app = state_;
    // GUI 自检和普通启动共用同一份页面编号和窗口生命周期。
    if (const char* page = std::getenv("VOC_GUI_START_PAGE")) {
        const int index = std::atoi(page);
        if (index >= 0 && index < screen::Count) app.page = index;
    }
    if (const char* theme = std::getenv("VOC_GUI_THEME")) {
        app.cfg.light_theme = std::string(theme) == "light";
    }
    if (std::getenv("VOC_GUI_AUTORUN")) {
        app.script = "那天在钟塔下听见的风声，至今还留在耳边。如果时间真的可以倒流，我想我们会选择再次相遇吧。";
        app.pending_autorun = true;   // 模型加载完成后由 DesktopApp::poll() 自动开始生成
    }
}

} // namespace voc::ui
