module;
#include <windows.h>

module voc.gui.platform;
import std;
import mkui;
import voc.gui.pages.gsv.gsv_i18n;

namespace voc::ui {

extern "C++" void configure_locale_font(Mk::MainWindow<Mk::window>& window) {
    wchar_t path[MAX_PATH]{};
    const auto length = GetWindowsDirectoryW(path, MAX_PATH);
    if (!length || length >= MAX_PATH) return;
    const auto fonts = std::filesystem::path(path) / L"Fonts";
    std::vector<Mk::wg2::FontSource> fallbacks{{fonts / L"msgothic.ttc"}, {fonts / L"malgun.ttf"}};
    // 台词和切片可以混用多种语言。界面语言只决定共享字形的回退顺序。
    if (gsv_ui_language() == "ko_KR") std::swap(fallbacks[0], fallbacks[1]);
    window.setFontFallbacks(Mk::wg2::FontRole::Ui, fallbacks);
    window.setFontFallbacks(Mk::wg2::FontRole::Mono, std::move(fallbacks));
}

} // namespace voc::ui
