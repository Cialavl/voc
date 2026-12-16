module;
// 窗口、任务通知与界面挂载由 MKUI 主循环驱动。
#include <windows.h>

module voc.gui.application;
import std;
import mkui;
import voc.gui.startup_hooks;
import voc.gui.main_window;
import voc.gui.testing;
import voc.gui.theme;
import voc.workflows;
import voc.gui.components;

namespace voc::ui {

namespace {
int run_realtime_check() {
    voc::App workflows;
    StartupHooks hooks;
    workflows.init([&] { hooks.apply(workflows); });
    while (workflows.config_loading()) {
        workflows.poll();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    const int result = workflows.run_realtime_selftest();
    workflows.shutdown();
    return result;
}
} // namespace

int run_desktop() {
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    if (std::getenv("VOC_REALTIME_SELFTEST")) return run_realtime_check();

    const char* checks = std::getenv("VOC_GUI_SELFTEST");
    std::optional<Mk::Window<MainWindow>> main;
    try {
        // 先以默认主题创建窗口。工作区配置异步返回后由主窗刷新主题和缩放。
        const AppConfig defaults;
        auto& style = Mk::engine().mainWindow();
        style.setExtraGlyphs(kGlyphs);
        set_palette_for(defaults.light_theme);
        style.setThemeForMonitor(make_theme(defaults.light_theme, kDesignFontSize * defaults.font_scale));
        const float dpi = mk::dpiScale();
        const auto [width, height] = Mk::workAreaSize(.75f, .80f,
            static_cast<int>(1440.f * dpi), static_cast<int>(880.f * dpi));

        main.emplace(Mk::Floating{}.size(width, height));
        main->business().attach(*main);
    } catch (const std::exception& error) {
        std::cerr << "[voc] MKUI window initialization failed: " << error.what() << '\n';
        if (main) {
            main->close();
            Mk::engine().run();
        }
        if (!checks)
            MessageBoxW(nullptr, L"无法初始化工作台。请检查显卡驱动和 Vulkan 运行环境。", L"声匠", MB_OK | MB_ICONERROR);
        return 1;
    }
    if (checks) return run_gui_checks(main->weak(), main->business().workflows, checks) ? 0 : 2;
    main->show();
    return Mk::engine().run();
}

} // namespace voc::ui
