export module voc.gui.pages.outputs.page_results;
import std;
import mkui;
import voc.gui.desktop_state;
export import voc.gui.components;

export extern "C++" {

// 生成记录页（mkui 控件树实现）。
//
// 迁移前实现见 out/backup/ui-pre-mkui-20261115/pages_results.cpp。
// 页面结构（全部由 mkui 控件组成，自绘视觉只放在 ChildRegion.body 回调里）：
//
//   HBox
//   ├─ Card(记录列表)  VBox[ 标题行 HBox(SectionTitle / Spacer / 打开输出目录 / 刷新列表),
//   │                         ChildRegion(结果行渲染回调) ]
//   └─ Card(预览)      VBox[ ChildRegion(空状态),
//                            VBox(预览内容)[ ChildRegion(文件名),
//                                            ChildRegion(元信息 chip),
//                                            ChildRegion(波形),
//                                            HBox(试听进度: 左时间 / ProgressBar / 右时间 / 时长信息),
//                                            HBox(播放 / 所在目录 / 删除),
//                                            InfoRow × 3, Spacer, Label(路径) ] ]
//
// 状态全部读写 DesktopApp：app.results / app.selected_result / app.result_scroll /
// app.clip_peaks / app.clip_playing / app.clip_path；删除确认走 mkui 的 ConfirmDialog
// （页面成员常驻，不每帧构造）。

namespace voc::ui {

struct ResultsPage {
	static constexpr auto id = mk::Id("resultsPage");

	DesktopApp* app = nullptr;

	// —— 左列：生成记录列表 ——
	using ListHead = mk::HBox<mk::Id("resListHead"),
		SectionTitle<mk::Id("resListTitle")>,
		mk::Spacer<mk::Id("resListGrow")>,
		mk::Button<mk::Id("resOpenDir")>,
		mk::Button<mk::Id("resRefresh")>>;

	using ListCol = mk::VBox<mk::Id("resListCol"),
		ListHead,
		mk::ChildRegion<mk::Id("resListBody")>>;

	// —— 右列：预览 ——
	using PreviewActions = mk::HBox<mk::Id("resActions"),
		mk::Button<mk::Id("resPlay")>,
		mk::Button<mk::Id("resOpenFolder")>,
		mk::Button<mk::Id("resDelete")>>;

	// 试听进度行：播放中 = 左时间 + ProgressBar + 右时间；未播放 = 时长 / 采样率信息行
	using PreviewPlayer = mk::HBox<mk::Id("resPlayer"),
		mk::Label<mk::Id("resPlayed")>,
		mk::ProgressBar<mk::Id("resProgress")>,
		mk::Label<mk::Id("resTotal")>,
		mk::Label<mk::Id("resTime")>>;

	using PreviewBody = mk::VBox<mk::Id("resPreviewBody"),
		mk::ChildRegion<mk::Id("resName")>,
		mk::ChildRegion<mk::Id("resMeta")>,
		mk::ChildRegion<mk::Id("resWave")>,
		PreviewPlayer,
		PreviewActions,
		InfoRow<mk::Id("resEngine")>,
		InfoRow<mk::Id("resRate")>,
		InfoRow<mk::Id("resWhere")>,
		mk::Spacer<mk::Id("resFill")>,
		mk::Label<mk::Id("resPath")>>;

	using PreviewCol = mk::VBox<mk::Id("resPreviewCol"),
		mk::ChildRegion<mk::Id("resPreviewEmpty")>,
		PreviewBody>;

	using Root = mk::HBox<mk::Id("resRoot"),
		mk::Card<mk::Id("resListCard"), ListCol>,
		mk::Card<mk::Id("resPreviewCard"), PreviewCol>>;

	Root root;
	Mk::wg2::ChromeSlot chromeSlot{};   // 内嵌状态槽（方案 A）

	// 删除确认框：mkui 标准对话框；常驻页面成员，open/回调只设置一次
	mk::ConfirmDialog confirm;
	std::string pending_delete;

	explicit ResultsPage(DesktopApp& a);
	void draw(const Rect& r);
};

} // namespace voc::ui

}
