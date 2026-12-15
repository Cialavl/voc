export module voc.gui.pages.system.logs.page;
import std;
import mkui;
import voc.gui.desktop_state;
export import voc.gui.components;

export extern "C++" {

namespace voc::ui {

namespace log_ui {
using namespace Mk::ui;
using Mk::ui::button;
using Mk::ui::card;

inline auto headUI() {
    return row("logHead"_id).children(
        customWidget("logTitle"_id, [] { return SectionTitle{}; }),
        spacer("logGrow"_id),
        button("logAll"_id, "全部"),
        button("logWarn"_id, "警告+"),
        button("logError"_id, "错误"),
        button("logCopy"_id, "复制全部"),
        button("logClear"_id, "清空"),
        button("logAuto"_id, "自动滚动"));
}

inline auto layout() {
    return card("logCard"_id).child(column("logCol"_id).children(headUI(), childRegion("logBody"_id)));
}

} // namespace log_ui

struct LogPage {
    static constexpr int destination = screen::Log;

    LogPage();
    LogPage(const LogPage&) = delete;
    LogPage& operator=(const LogPage&) = delete;
    ~LogPage();

	DesktopApp* app = nullptr;

	decltype(Mk::ui::part(log_ui::layout())) root{log_ui::layout()};
	mk::ChromeSlot chromeSlot{};

	void bind(DesktopApp& a);
	void draw(const Rect& r);
};

} // namespace voc::ui

}
