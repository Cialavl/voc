export module voc.gui.pages.longcat.voice_library.page_library;
import std;
import mkui;
import voc.gui.desktop_state;
export import voc.gui.components;

export extern "C++" {

// 音色库页：mkui(wg2) 持久化组合控件（左右两张 Card）。
//   - 左：标题（音色库 · N 个音色）+「重新扫描」/ 搜索框（铺满卡片、仅 placeholder）/ 角色筛选 chips / 音色列表；
//   - 右：详情（头像 + 名称 / 参考音波形 / 试听进度行 / 试听 + 设为当前音色 / 参考台词与来源 / 目录行）。
// 迁移前的直绘实现见 out/backup/ui-pre-mkui-20261115/pages_library.cpp。
//
// 约定：
//   - 控件对象全部放在 root 静态树里（wg2 按对象地址登记状态，不能每帧临时构造）；
//   - Card 没有 at()：root.at<Id("...")>().child.at<Id("...")>() 逐层取；
//   - 自绘（chips / 列表行 / 头像 / 波形 / 台词）只出现在 ChildRegion.body 回调里，复用 widgets.h；
//   - app.search_buf（char[128]）与 wg2 InputText 的内部缓冲双向同步（见 .cpp）。

namespace voc::ui {

struct LibraryPage {
	static constexpr auto id = mk::Id("libraryPage");

	DesktopApp* app = nullptr;

	// —— 左列：标题 / 搜索 / 角色筛选 / 音色列表 ——
	using ListHead = mk::HBox<mk::Id("libHead"),
		SectionTitle<mk::Id("libTitle")>,
		mk::Spacer<mk::Id("libHeadGrow")>,
		mk::Button<mk::Id("libRescan")>>;

	// 搜索行：不再放左侧「搜索」标签，输入框铺满卡片宽度（placeholder 自解释）
	using ListSearchRow = mk::HBox<mk::Id("libSearchRow"),
		mk::InputText<mk::Id("libSearch"), 128>>;

	using ListCol = mk::VBox<mk::Id("libCol"),
		ListHead,
		ListSearchRow,
		mk::ChildRegion<mk::Id("libChips")>,
		mk::ChildRegion<mk::Id("libList")>>;

	// —— 右列：详情（无选中音色时显示空状态）——
	using DetailActions = mk::HBox<mk::Id("libActions"),
		mk::Button<mk::Id("libPlay")>,
		mk::Button<mk::Id("libUse")>,
		mk::Spacer<mk::Id("libActionsGrow")>>;

	// 试听进度行：播放中 = 左时间 + ProgressBar + 右时间；未播放 = 时长 / 采样率信息行
	using DetailPlayer = mk::HBox<mk::Id("libPlayer"),
		mk::Label<mk::Id("libPlayed")>,
		mk::ProgressBar<mk::Id("libProgress")>,
		mk::Label<mk::Id("libTotal")>,
		mk::Label<mk::Id("libAudioInfo")>>;

	using DetailBottom = mk::HBox<mk::Id("libBottom"),
		mk::Tooltip<mk::Id("libDirTip"), mk::EllipsisLabel<mk::Id("libDir")>>,
		mk::Spacer<mk::Id("libBottomGrow")>,
		mk::Button<mk::Id("libOpenDir")>>;

	using DetailCol = mk::VBox<mk::Id("libDetailCol"),
		mk::ChildRegion<mk::Id("libEmpty")>,
		mk::ChildRegion<mk::Id("libHeadInfo")>,
		mk::ChildRegion<mk::Id("libWave")>,
		DetailPlayer,
		DetailActions,
		mk::ChildRegion<mk::Id("libText")>,
		DetailBottom>;

	using Root = mk::HBox<mk::Id("libRoot"),
		mk::Card<mk::Id("libListCard"), ListCol>,
		mk::Card<mk::Id("libDetailCard"), DetailCol>>;

	Root root;
	Mk::wg2::ChromeSlot chromeSlot{};   // 内嵌状态槽（方案 A）

	explicit LibraryPage(DesktopApp& a);
	void draw(const Rect& r);
};

} // namespace voc::ui

}
