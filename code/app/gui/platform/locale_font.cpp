module;
#include <windows.h>

module voc.gui.platform;
import std;
import mkui;
import voc.gui.pages.gsv.gsv_i18n;

namespace voc::ui {

extern "C++" void configure_locale_font(Mk::MainWindow<Mk::window>& window) {
    const auto locale = gsv_ui_language();
    if (locale != "ko_KR" && locale != "ja_JP") return;
    wchar_t path[MAX_PATH]{};
    const auto length = GetWindowsDirectoryW(path, MAX_PATH);
    if (!length || length >= MAX_PATH) return;
    const auto fallback = std::filesystem::path(path) / L"Fonts"
        / (locale == "ko_KR" ? L"malgun.ttf" : L"msgothic.ttc");
    window.setFontFallbacks(Mk::wg2::FontRole::Ui, {{fallback}});
    window.setFontFallbacks(Mk::wg2::FontRole::Mono, {{fallback}});
}

} // namespace voc::ui
