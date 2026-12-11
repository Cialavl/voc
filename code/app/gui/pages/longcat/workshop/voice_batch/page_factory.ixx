export module voc.gui.pages.longcat.workshop.voice_batch.page_factory;
import std;
import mkui;
import voc.gui.desktop_state;
export import voc.gui.components;

export extern "C++" {

// 音色工厂页：mkui(wg2) 持久化组合控件（左右两张 Card）。
//   - 左：素材目录 / 输出音色库 / 切片预设（快速·标准·高质量）+ 操作按钮；
//   - 右：运行状态（阶段 / 进度条 / 进度文本 / 汇总）+ 日志区（ChildRegion.body 自绘）。
// 迁移前的直绘实现见 out/backup/ui-pre-mkui-20261115/pages_factory.cpp。
//
// 约定：
//   - 控件对象全部放在 root 静态树里（wg2 按对象地址登记状态，不能每帧临时构造）；
//   - Card 没有 at()，卡片内部用 root.at<Id("card")>().child.at<Id("...")>() 逐层取；
//   - 自绘只出现在日志区 ChildRegion.body 回调里（复用 widgets.h 的 text/text_clipped）。

namespace voc::ui {

struct FactoryPage {
	static constexpr auto id = mk::Id("factoryPage");

	DesktopApp* app = nullptr;

	// —— 左列：目录 + 切片预设 + 操作 ——
	// 切片参数（置信度 / VAD / 开关 / 引擎）统一在「设置 → 声音切片」里，本页只放入口与预设。
	using ParamsCol = mk::VBox<mk::Id("factoryParams"),
		SectionTitle<mk::Id("factoryHead")>,
		PathRow<mk::Id("factoryRaw")>,
		PathRow<mk::Id("factoryVoices")>,
		mk::HBox<mk::Id("factoryPresetRow"),
			mk::Label<mk::Id("factoryPresetLabel")>,
			mk::Spacer<mk::Id("factoryPresetGrow")>,
			mk::Button<mk::Id("factorySliceQuick")>,
			mk::Button<mk::Id("factorySliceStd")>,
			mk::Button<mk::Id("factorySliceHigh")>>,
		mk::Label<mk::Id("factoryPresetHint")>,
		mk::Label<mk::Id("factoryParamsLink")>,
		mk::Spacer<mk::Id("factoryFill")>,
		mk::HBox<mk::Id("factoryActions"),
			mk::Button<mk::Id("factoryRun")>,
			mk::Button<mk::Id("factoryCancel")>,
			mk::Button<mk::Id("factoryOpen")>>>;

	// 状态统一在窗口底部状态栏显示；本页只保留一张全宽参数卡。
	using Root = mk::HBox<mk::Id("factoryRoot"),
		mk::Card<mk::Id("factoryParamsCard"), ParamsCol>>;

	Root root;
	Mk::wg2::ChromeSlot chromeSlot{};   // 内嵌状态槽（方案 A）
	bool slice_mode = false;            // false = 音色工厂；true = 语音切片（只输出切片）

	explicit FactoryPage(DesktopApp& a, bool slice_mode = false);
	void draw(const Rect& r);
};

} // namespace voc::ui

}
