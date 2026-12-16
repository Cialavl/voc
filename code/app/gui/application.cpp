module voc.gui.application;
import std;
import mkui;
import voc.gui.main_window;
import voc.gui.testing;
import voc.gui.theme;
import voc.gui.platform;

namespace voc::ui {
namespace {
// 字形与首帧主题须在 MKUI 装配首个窗口前提供。用户配置由工作台异步载入。
Mk::Floating initial_placement() {
    const AppConfig defaults;
    auto& style = Mk::engine().mainWindow();
    style.setExtraGlyphs(kGlyphs);
    style.setThemeForMonitor(make_theme(defaults.light_theme, kDesignFontSize * defaults.font_scale));
    const float dpi = mk::dpiScale();
    const auto [width, height] = Mk::workAreaSize(.75f, .80f,
        static_cast<int>(1440.f * dpi), static_cast<int>(880.f * dpi));
    return Mk::Floating{}.size(width, height);
}
} // namespace

int run_desktop(const char* checks) try {
    Mk::Window<Workbench> main(initial_placement());
    // 窗口注册完成后才能取得消息端点并创建子窗口。
    main->attach(main);
    if (checks) return run_gui_checks(main.weak(), main->workflows, checks) ? 0 : 2;
    main.show();
    return Mk::engine().run();
} catch (const std::exception& error) {
    std::cerr << "[voc] MKUI: " << error.what() << '\n';
    if (!checks) report_window_error();
    return 1;
}

} // namespace voc::ui
