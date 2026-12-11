export module voc.gui.pages.system.logs.page;
import std;
import mkui;
import voc.gui.desktop_state;
export import voc.gui.components;

export extern "C++" {

namespace voc::ui {

struct LogPage {
	static constexpr auto id = mk::Id("logPage");

	DesktopApp* app = nullptr;

	using Head = mk::HBox<mk::Id("logHead"),
		SectionTitle<mk::Id("logTitle")>,
		mk::Spacer<mk::Id("logGrow")>,
		mk::Button<mk::Id("logAll")>,
		mk::Button<mk::Id("logWarn")>,
		mk::Button<mk::Id("logError")>,
		mk::Button<mk::Id("logCopy")>,
		mk::Button<mk::Id("logClear")>,
		mk::Button<mk::Id("logAuto")>>;

	using Root = mk::Card<mk::Id("logCard"),
		mk::VBox<mk::Id("logCol"),
			Head,
			mk::ChildRegion<mk::Id("logBody")>>>;

	Root root;
	mk::ChromeSlot chromeSlot{};   // 内嵌状态槽（方案 A）

	explicit LogPage(DesktopApp& a);
	void draw(const Rect& r);
};

} // namespace voc::ui

}
