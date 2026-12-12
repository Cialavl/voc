import std;
import mkui;
import voc.gui.components;
import voc.gui.shell;

import voc.ui.page_registry;

namespace voc::ui {
namespace {
struct TabColors {
    TabColors() {
        const bool light = is_light_theme();
        mk::backend::PushStyleColor(mk::ColorSlot::TabActive,
            light ? Vec4{.79f, .90f, .86f, 1.f} : Vec4{.16f, .33f, .30f, 1.f});
        mk::backend::PushStyleColor(mk::ColorSlot::TabHovered,
            light ? Vec4{.85f, .94f, .91f, 1.f} : Vec4{.21f, .41f, .37f, 1.f});
    }
    ~TabColors() { mk::backend::PopStyleColor(2); }
};
} // namespace

void WorkshopPage::draw(const Rect &bounds) {
    static const std::vector<std::string> tabs{"切片编辑", "批量音色包"};
    const float fs = mk::metrics::fontSize();
    Rect body = bounds;
    segmented("##workshopMode", cut_top(body, fs * 1.8f, fs * .4f), tabs, app.craft_tab_index);
    if (app.craft_tab_index == 0)
        editor.draw(body);
    else
        factory.draw(body);
}

void Pages::draw(int index, const Rect &bounds) {
    // Positions are persisted by settings, shortcuts and the headless screenshot tool.
    using Layout = PageLayout<&Pages::studio, &Pages::library, &Pages::results, &Pages::log, &Pages::settings,
                              &Pages::workshop, &Pages::rvc, &Pages::train, &Pages::gsv, &Pages::realtime,
                              &Pages::workshop>;
    if ((index != 5 && index != 10) || workshop.app.craft_tab_index != 0)
        workshop.editor.leave_preview();
    if (index != 8) gsv.leave();
    const TabColors colors;
    Layout::draw(*this, index, bounds);
}
} // namespace voc::ui
