#pragma once
// 页面层：工作台 / 音色库 / 生成记录 / 运行日志 / 设置 / 音色工厂。
//
// 迁移约定（mkui 化）：
//   - 页面是持久化组合控件：持有 `root`（wg2 静态控件树）或自带 draw()，
//     由内容区每帧调用 layout()/draw()；
//   - 布局用 mkui 容器（VBox/HBox/Card/Overlay…），控件用 mkui 控件（Label/Button/SliderF…）；
//   - 自绘视觉（图标/波形/头像等）只允许出现在 mkui 的渲染回调（FnWidget/ChildRegion.body）里。
#include "app.h"
#include "ui/theme.h"

#include <imgui_mk/ui/wg2/wg2.h>

#include <functional>
#include <string>

namespace voc::ui {

using Mk::wg2::Rect;
using Mk::wg2::Size;
using Mk::wg2::Policy;
namespace mk = Mk::wg2;

// ============================================================================
// mkui(wg2) 通用小件
// ============================================================================

// 零高度「每帧回调」控件：布局上不占高度，draw() 每帧调用一次 fn。
// （当前 mkui 版本没有 mk::Update，这里按 StaticWidget 协议做最小实现替代。）
template<mk::FixedString Id, class F = std::function<void()>>
struct TickWidget {
	static constexpr auto id = Id;
	F fn;

	// hint 高度 0：VBox 不会给它留空间；宽度跟随容器，避免影响横向布局
	Size hint(const Size& avail) const { return Size{avail.w > 0.0f ? avail.w : 0.0f, 0.0f}; }
	Policy policy() const { return Policy{Policy::Expanding, Policy::Preferred}; }
	void draw(const Rect&) {
		if (fn) fn();
	}
	Mk::wg2::ChromeSlot chromeSlot{};
};

// 统一卡片样式：所有页面卡片共用一套内外边距/圆角/底色，避免逐页漂移。
template<class CardT>
inline void style_card(CardT& card, float fs, bool elevated = false) {
	card.marginX = 0.0f;
	card.marginY = 0.0f;
	card.paddingX = fs * (elevated ? 1.25f : 1.10f);
	card.paddingY = fs * (elevated ? 1.00f : 0.85f);
	card.rounding = fs * 0.60f;
	card.border = true;
	card.background = mk::col(mk::Col::ChildBg);
}

// 节标题：主标题 + 灰色副标题（副标题为空时不占位）
template<mk::FixedString Id>
struct SectionTitle {
	static constexpr auto id = Id;

	std::string title;
	std::string subtitle;
	Vec4 subtitle_tint{-1.0f, 0.0f, 0.0f, 0.0f};   // x<0 = 默认灰（主题 text_dim）

	mk::Colored<mk::Id("t"), mk::Label<mk::Id("tLabel")>> title_;
	mk::Colored<mk::Id("s"), mk::Label<mk::Id("sLabel")>> subtitle_;

	Mk::wg2::ChromeSlot chromeSlot{};   // StaticWidget 协议要求（状态随控件对象生命周期）

	SectionTitle() = default;
	SectionTitle(std::string t, std::string s) : title(std::move(t)), subtitle(std::move(s)) {}

	Size hint(const Size& avail) const {
		const float fs = mk::metrics::fontSize();
		const float h = fs * 1.08f + (subtitle.empty() ? 0.0f : fs * 0.64f + 3.0f);
		return Size{avail.w > 0.0f ? avail.w : 240.0f, h};
	}
	Policy policy() const { return Policy{}; }

	void draw(const Rect& r) {
		const float fs = mk::metrics::fontSize();
		title_.color = pal().text;
		subtitle_.color = subtitle_tint.x < 0.0f ? pal().text_dim : subtitle_tint;
		title_.child.text = title;
		subtitle_.child.text = subtitle;
		mk::setVisible(subtitle_, !subtitle.empty());
		const float titleH = fs * 1.08f;
		const float subH = subtitle.empty() ? 0.0f : fs * 0.64f + 3.0f;
		const float y = r.y + (r.h - titleH - subH) * 0.5f;
		mk::layout(title_, Rect{r.x, y, r.w, titleH});
		if (!subtitle.empty()) mk::layout(subtitle_, Rect{r.x, y + titleH + 3.0f, r.w, subH});
	}
};

// 路径行：标题 + 值（省略号）+ 右侧按钮
template<mk::FixedString Id>
struct PathRow {
	static constexpr auto id = Id;

	std::string label;
	std::function<std::string()> valueFn;
	std::function<void()> onOpen;
	std::function<void()> onBrowse;
	std::string openLabel = "打开";
	bool showOpen = true;
	bool showBrowse = true;
	bool compact = false;   // 紧凑单行：标签 + 值同一行（设置页路径行用）；false = 两行排版

	mk::Label<mk::Id("pl")> label_;
	mk::EllipsisLabel<mk::Id("pv")> value_;
	mk::Button<mk::Id("po")> open_;
	mk::Button<mk::Id("pb")> browse_;

	PathRow() = default;
	mk::ChromeSlot chromeSlot{};   // 内嵌状态槽（方案 A）

	Size hint(const Size& avail) const {
		const float fs = mk::metrics::fontSize();
		return Size{avail.w > 0.0f ? avail.w : 320.0f, fs * (compact ? 2.6f : 3.6f)};
	}
	Policy policy() const { return Policy{Policy::Preferred, Policy::Minimum}; }

	void draw(const Rect& r) {
		const float fs = mk::metrics::fontSize();
		const float bw = fs * 4.6f, bh = fs * 2.0f, gap = fs * 0.35f;
		const float pad = fs * 0.75f;

		label_.text = label;
		label_.textColor = mk::Col::TextDisabled;
		value_.valueFn = valueFn;
		open_.label = openLabel;
		open_.onClick = onOpen;
		browse_.label = "浏览";
		browse_.onClick = onBrowse;
		mk::setVisible(open_, showOpen);
		mk::setVisible(browse_, showBrowse);

		Rect browse{r.x + r.w - pad - bw, r.y + (r.h - bh) * 0.5f, bw, bh};
		Rect open{browse.x - bw - gap, browse.y, bw, bh};
		// 文本右边界 = 最左侧可见按钮（否则长路径会压到「打开」按钮下面）
		float textRight = showOpen ? open.x : (showBrowse ? browse.x : r.x + r.w - pad);
		if (compact) {
			// 单行：标签（灰）+ 值（省略号）
			const float lw = mk::metrics::textSize(label.c_str()).x;
			const float h = fs * 0.84f;
			const float y = r.y + (r.h - h) * 0.5f;
			mk::layout(label_, Rect{r.x + pad, y, lw, h});
			mk::layout(value_, Rect{r.x + pad + lw + gap, y,
				std::max(0.0f, textRight - r.x - pad - lw - gap * 2.0f), h});
		} else {
			Rect text{r.x + pad, r.y + fs * 0.42f, std::max(0.0f, textRight - r.x - pad - gap), fs * 1.4f};
			Rect value{r.x + pad, r.y + fs * 1.32f, std::max(0.0f, textRight - r.x - pad - gap), fs * 1.4f};
			mk::layout(label_, text);
			mk::layout(value_, value);
		}
		if (showOpen) mk::layout(open_, open);
		if (showBrowse) mk::layout(browse_, browse);
	}
};

// 信息行：左键右值（右对齐）
template<mk::FixedString Id>
struct InfoRow {
	static constexpr auto id = Id;

	std::string key;
	std::string value;

	mk::Label<mk::Id("ik")> key_;
	mk::Label<mk::Id("iv")> value_;

	InfoRow() = default;
	InfoRow(std::string k, std::string v) : key(std::move(k)), value(std::move(v)) {}
	mk::ChromeSlot chromeSlot{};   // 内嵌状态槽（方案 A）

	Size hint(const Size& avail) const {
		const float fs = mk::metrics::fontSize();
		return Size{avail.w > 0.0f ? avail.w : 200.0f, fs * 1.95f};
	}
	Policy policy() const { return Policy{}; }

	void draw(const Rect& r) {
		const float fs = mk::metrics::fontSize();
		key_.text = key;
		key_.textColor = mk::Col::TextDisabled;
		value_.text = value;
		value_.textColor = -1;
		const float h = fs * 0.78f;
		mk::layout(key_, Rect{r.x, r.y + (r.h - h) * 0.5f, r.w * 0.5f, h});
		const float vw = mk::metrics::textSize(value.c_str()).x;
		mk::layout(value_, Rect{r.x + r.w - vw, r.y + (r.h - h) * 0.5f, vw, h});
	}
};

// 样式化按钮：wg2 在样式作用域外计算 hint（用默认 FramePadding），若样式改了 padding，
// 按钮实际绘制会比 hint 更大、压住后面的控件。这里套样式的同时把尺寸固定成
// 「文字 + 2×padding」，让布局与绘制一致（未 setStretch 的按钮才锁宽）。
template<class W>
inline void apply_button_style(W&& w, const mk::WidgetStyle& style, float fs) {
	mk::styleOf(w) = style;
	if (!style.padding) return;
	mk::sizeOf(w).fixedH = fs + style.padding->y * 2.0f;
	if (mk::widgetChrome(w).stretch <= 0.0f) {
		if constexpr (requires { w.label; }) {
			const float tw = mk::metrics::textSize(w.label.c_str()).x;
			mk::sizeOf(w).fixedW = tw + style.padding->x * 2.0f;
		}
	}
}

// ============================================================================
// 设置页（mkui 控件树）
// ============================================================================

// 模型文件行（「模型管理」卡单列清单中的一行）：文件名（左）+ 状态/大小（右对齐）。
// 数据由页面每帧从缓存的 ModelStatus 填入；颜色 success / danger 由页面给出。
template<mk::FixedString Id>
struct ModelFileRow {
	static constexpr auto id = Id;

	std::string name;
	std::string status;            // 「已就绪 · 1.8 GB」/「缺失」
	Vec4 statusColor{0.6f, 0.6f, 0.6f, 1.0f};

	mk::Label<mk::Id("mfName")> name_;
	mk::Colored<mk::Id("mfState"), mk::Label<mk::Id("mfStateLabel")>> state_;

	Size hint(const Size& avail) const {
		const float fs = mk::metrics::fontSize();
		return Size{avail.w > 0.0f ? avail.w : 160.0f, fs * 1.15f};
	}
	Policy policy() const { return Policy{}; }

	void draw(const Rect& r) {
		const float fs = mk::metrics::fontSize();
		const float h = fs * 0.84f;
		const float y = r.y + (r.h - h) * 0.5f;
		name_.text = name;
		name_.textColor = mk::Col::TextDisabled;
		state_.child.text = status;
		state_.color = statusColor;
		// 状态右对齐：按实际字号量宽（Label 用默认字号绘制，别用 0.84fs 量），留 0.35em 余量防省略号
		const float stW = std::min(r.w * 0.71f, mk::metrics::textSizeAt(fs, status).x + fs * 0.35f);
		mk::layout(name_, Rect{r.x, y, std::max(0.0f, r.w - stW - fs * 0.6f), h});
		mk::layout(state_, Rect{r.x + r.w - stW, y, stW, h});
	}
	mk::ChromeSlot chromeSlot{};   // 内嵌状态槽（方案 A）
};

struct SettingsPage {
	static constexpr auto id = mk::Id("settingsPage");

	App* app = nullptr;

	// ============================ 常规：路径 + 模型 ============================

	using PathsCol = mk::VBox<mk::Id("pathsCol"),
		SectionTitle<mk::Id("pathsHead")>,
		PathRow<mk::Id("rowRoot")>,
		PathRow<mk::Id("rowVoices")>,
		PathRow<mk::Id("rowOut")>,
		PathRow<mk::Id("rowCfg")>,
		mk::HBox<mk::Id("pathsActions"),
			mk::Button<mk::Id("save")>,
			mk::Button<mk::Id("rescan")>,
			mk::Spacer<mk::Id("actionsGrow")>>,
		mk::Label<mk::Id("pathsTip")>,
		mk::Spacer<mk::Id("pathsFill")>>;

	using ModelsFilesCol = mk::VBox<mk::Id("modelsFiles"),
		ModelFileRow<mk::Id("file0")>,
		ModelFileRow<mk::Id("file1")>,
		ModelFileRow<mk::Id("file2")>,
		ModelFileRow<mk::Id("file3")>,
		ModelFileRow<mk::Id("file4")>>;

	using ModelsCol = mk::VBox<mk::Id("modelsCol"),
		SectionTitle<mk::Id("modelsHead")>,
		PathRow<mk::Id("rowModelDir")>,
		ModelsFilesCol,
		mk::Spacer<mk::Id("modelsFill")>,
		mk::ProgressBar<mk::Id("modelsBar")>,
		mk::HBox<mk::Id("modelsActions"),
			mk::Label<mk::Id("modelsIssues")>,
			mk::Spacer<mk::Id("modelActionsGrow")>,
			mk::Button<mk::Id("modelRescan")>,
			mk::Button<mk::Id("modelLoad")>,
			mk::Button<mk::Id("modelUnload")>>>;

	using GeneralCol = mk::VBox<mk::Id("tabGeneralCol"),
		mk::Card<mk::Id("pathsCard"), PathsCol>,
		mk::Card<mk::Id("modelsCard"), ModelsCol>,
		mk::Spacer<mk::Id("generalFill")>>;

	// ============================ 模型加载（龙猫 / GSV / RVC） ============================
	// 每个模块：目录行（自动探测 <exe>\models\...，可手动指定）+ 区块状态行。

	using ModelLoadLongcatBlocks = mk::VBox<mk::Id("mlLongcatBlocks"),
		ModelFileRow<mk::Id("mlLc0")>,
		ModelFileRow<mk::Id("mlLc1")>,
		ModelFileRow<mk::Id("mlLc2")>,
		ModelFileRow<mk::Id("mlLc3")>,
		ModelFileRow<mk::Id("mlLc4")>>;

	using ModelLoadGsvBlocks = mk::VBox<mk::Id("mlGsvBlocks"),
		ModelFileRow<mk::Id("mlGsv0")>,
		ModelFileRow<mk::Id("mlGsv1")>,
		ModelFileRow<mk::Id("mlGsv2")>,
		ModelFileRow<mk::Id("mlGsv3")>,
		ModelFileRow<mk::Id("mlGsv4")>,
		ModelFileRow<mk::Id("mlGsv5")>>;

	using ModelLoadRvcBlocks = mk::VBox<mk::Id("mlRvcBlocks"),
		ModelFileRow<mk::Id("mlRvc0")>,
		ModelFileRow<mk::Id("mlRvc1")>,
		ModelFileRow<mk::Id("mlRvc2")>,
		ModelFileRow<mk::Id("mlRvc3")>>;

	using ModelLoadCol = mk::VBox<mk::Id("modelLoadCol"),
		SectionTitle<mk::Id("modelLoadHead")>,
		mk::Label<mk::Id("modelLoadIntro")>,
		mk::HBox<mk::Id("mlLongcatHead"),
			mk::Label<mk::Id("mlLongcatTitle")>,
			mk::Spacer<mk::Id("mlLongcatGrow")>,
			mk::Button<mk::Id("mlLongcatDefault")>>,
		PathRow<mk::Id("mlRowLongcat")>,
		ModelLoadLongcatBlocks,
		mk::Spacer<mk::Id("mlGap1")>,
		mk::HBox<mk::Id("mlGsvHead"),
			mk::Label<mk::Id("mlGsvTitle")>,
			mk::Spacer<mk::Id("mlGsvGrow")>,
			mk::Button<mk::Id("mlGsvDefault")>>,
		PathRow<mk::Id("mlRowGsvModels")>,
		PathRow<mk::Id("mlRowGsvFrontend")>,
		PathRow<mk::Id("mlRowGsvUvr")>,
		PathRow<mk::Id("mlRowGsvTrainingBase")>,
		ModelLoadGsvBlocks,
		mk::Spacer<mk::Id("mlGap2")>,
		mk::HBox<mk::Id("mlRvcHead"),
			mk::Label<mk::Id("mlRvcTitle")>,
			mk::Spacer<mk::Id("mlRvcGrow")>,
			mk::Button<mk::Id("mlRvcDefault")>>,
		PathRow<mk::Id("mlRowRvcRoot")>,
		PathRow<mk::Id("mlRowRvcModel")>,
		PathRow<mk::Id("mlRowRvcIndex")>,
		ModelLoadRvcBlocks,
		mk::Spacer<mk::Id("mlGap3")>,
		mk::Label<mk::Id("modelLoadNote")>,
		mk::Spacer<mk::Id("modelLoadFill")>>;

	using DeviceMatrixCol = mk::VBox<mk::Id("deviceCol"),
		SectionTitle<mk::Id("deviceHead")>,
		mk::Label<mk::Id("deviceIntro")>,
		mk::ChildRegion<mk::Id("deviceMatrix")>,
		mk::Spacer<mk::Id("deviceFill")>>;

	using DeviceMatrixCard = mk::Card<mk::Id("deviceCard"), DeviceMatrixCol>;

	using ModelLoadTabCol = mk::VBox<mk::Id("tabModelCol"),
		DeviceMatrixCard,
		mk::Card<mk::Id("modelLoadCard"), ModelLoadCol>,
		mk::Spacer<mk::Id("modelPageFill")>>;

	using ModelLoadTab = mk::VBox<mk::Id("tabModelWrap"),
		mk::ScrollArea<mk::Id("modelScroll"), ModelLoadTabCol>>;

	// ============================ 生成 ============================

	using GenCol = mk::VBox<mk::Id("genCol"),
		SectionTitle<mk::Id("genHead")>,
		mk::Label<mk::Id("genIntro")>,
		mk::HBox<mk::Id("genPresetRow"),
			mk::Label<mk::Id("genPresetLabel")>,
			mk::Spacer<mk::Id("genPresetGrow")>,
			mk::Button<mk::Id("genQuick")>,
			mk::Button<mk::Id("genStd")>,
			mk::Button<mk::Id("genHigh")>>,
		mk::Label<mk::Id("genPresetHint")>,
		mk::Spacer<mk::Id("genGap1")>,
		mk::HBox<mk::Id("stepsHead"),
			mk::Label<mk::Id("stepsLabel")>,
			mk::Spacer<mk::Id("stepsGrow")>,
			mk::Label<mk::Id("stepsValue")>>,
		mk::SliderInt<mk::Id("steps")>,
		mk::Label<mk::Id("stepsHint")>,
		mk::Spacer<mk::Id("genGap2")>,
		mk::HBox<mk::Id("guideHead"),
			mk::Label<mk::Id("guideLabel")>,
			mk::Spacer<mk::Id("guideGrow")>,
			mk::Label<mk::Id("guideValue")>>,
		mk::SliderF<mk::Id("guidance")>,
		mk::Label<mk::Id("guidanceHint")>,
		mk::Spacer<mk::Id("genGap3")>,
		mk::Label<mk::Id("methodLabel")>,
		mk::HBox<mk::Id("methodRow"),
			mk::Button<mk::Id("methodApg")>,
			mk::Button<mk::Id("methodCfg")>,
			mk::Spacer<mk::Id("methodGrow")>>,
		mk::Label<mk::Id("methodHint")>,
		mk::Spacer<mk::Id("genGap4")>,
		mk::Label<mk::Id("encoderLabel")>,
		mk::Combo<mk::Id("encoder")>,
		mk::Label<mk::Id("encoderHint")>,
		mk::Spacer<mk::Id("genFill")>>;

	using GenerateCol = mk::VBox<mk::Id("tabGenerateCol"),
		mk::Card<mk::Id("genCard"), GenCol>,
		mk::Spacer<mk::Id("genPageFill")>>;

	// ============================ 声音切片 ============================

	using SliceAdvanced = mk::VBox<mk::Id("sliceAdvancedCol"),
		mk::HBox<mk::Id("vadPresetRow"),
			mk::Label<mk::Id("vadPresetLabel")>,
			mk::Spacer<mk::Id("vadPresetGrow")>,
			mk::Button<mk::Id("vadPresetLoose")>,
			mk::Button<mk::Id("vadPresetStd")>,
			mk::Button<mk::Id("vadPresetStrict")>>,
		mk::Label<mk::Id("vadPresetHint")>,
		mk::Label<mk::Id("vadLabel")>,
		mk::HBox<mk::Id("vadRow"),
			mk::DragF<mk::Id("vadPad")>,
			mk::DragF<mk::Id("vadGap")>,
			mk::DragF<mk::Id("vadMin")>>,
		mk::Label<mk::Id("vadHint")>,
		mk::Spacer<mk::Id("sliceAdvGap")>,
		mk::Label<mk::Id("engineLabel")>,
		mk::HBox<mk::Id("engineRow"),
			mk::Button<mk::Id("engineStd")>,
			mk::Button<mk::Id("engineCompat")>,
			mk::Spacer<mk::Id("engineGrow")>>,
		mk::Label<mk::Id("engineHint")>>;

	using SliceCol = mk::VBox<mk::Id("sliceCol"),
		SectionTitle<mk::Id("sliceHead")>,
		mk::Label<mk::Id("sliceIntro")>,
		mk::HBox<mk::Id("slicePresetRow"),
			mk::Label<mk::Id("slicePresetLabel")>,
			mk::Spacer<mk::Id("slicePresetGrow")>,
			mk::Button<mk::Id("sliceQuick")>,
			mk::Button<mk::Id("sliceStd")>,
			mk::Button<mk::Id("sliceHigh")>>,
		mk::Label<mk::Id("slicePresetHint")>,
		mk::Spacer<mk::Id("sliceGap1")>,
		mk::Label<mk::Id("sliceModelLabel")>,
		PathRow<mk::Id("sliceWhisper")>,
		PathRow<mk::Id("sliceVad")>,
		PathRow<mk::Id("sliceCtc")>,
		mk::Label<mk::Id("sliceModelHint")>,
		mk::Spacer<mk::Id("sliceGap2")>,
		mk::HBox<mk::Id("confHead"),
			mk::Label<mk::Id("confLabel")>,
			mk::Spacer<mk::Id("confGrow")>,
			mk::Label<mk::Id("confValue")>>,
		mk::SliderF<mk::Id("sliceConf")>,
		mk::Label<mk::Id("confHint")>,
		mk::Spacer<mk::Id("sliceGap3")>,
		mk::HBox<mk::Id("sliceToggles"),
			mk::CheckBox<mk::Id("segAsr")>,
			mk::CheckBox<mk::Id("recover")>,
			mk::Spacer<mk::Id("sliceToggleGrow")>,
			mk::CheckBox<mk::Id("strict")>>,
		mk::Label<mk::Id("toggleHint")>,
		mk::Spacer<mk::Id("sliceGap4")>,
		mk::Collapsing<mk::Id("sliceAdvanced"), SliceAdvanced>,
		mk::Spacer<mk::Id("sliceFill")>>;

	using SliceTabCol = mk::VBox<mk::Id("tabSliceCol"),
		mk::Card<mk::Id("sliceCard"), SliceCol>,
		mk::Spacer<mk::Id("slicePageFill")>>;

	// ============================ 外观 / 关于 ============================

	using LookCol = mk::VBox<mk::Id("lookCol"),
		SectionTitle<mk::Id("lookHead")>,
		mk::Label<mk::Id("themeLabel")>,
		mk::HBox<mk::Id("themeRow"),
			mk::Button<mk::Id("themeDark")>,
			mk::Button<mk::Id("themeLight")>,
			mk::Spacer<mk::Id("themeGrow")>>,
		mk::Spacer<mk::Id("lookGap")>,
		InfoRow<mk::Id("scaleInfo")>,
		mk::SliderF<mk::Id("scale")>,
		mk::Label<mk::Id("scaleHint")>,
		mk::Spacer<mk::Id("lookFill")>>;

	using LookTabCol = mk::VBox<mk::Id("tabLookCol"),
		mk::Card<mk::Id("lookCard"), LookCol>,
		mk::Spacer<mk::Id("lookPageFill")>>;

	using AboutCol = mk::VBox<mk::Id("aboutCol"),
		SectionTitle<mk::Id("aboutHead")>,
		InfoRow<mk::Id("abVer")>,
		InfoRow<mk::Id("abUi")>,
		InfoRow<mk::Id("abEngine")>,
		InfoRow<mk::Id("abModel")>,
		InfoRow<mk::Id("abSpec")>,
		mk::Spacer<mk::Id("aboutGap")>,
		InfoRow<mk::Id("abCfg")>,
		mk::Spacer<mk::Id("aboutFill")>,
		mk::HBox<mk::Id("aboutBtns1"),
			mk::Button<mk::Id("docs")>,
			mk::Button<mk::Id("rootDir")>,
			mk::Spacer<mk::Id("aboutGrow1")>>,
		mk::HBox<mk::Id("aboutBtns2"),
			mk::Button<mk::Id("reset")>,
			mk::Button<mk::Id("quit")>,
			mk::Spacer<mk::Id("aboutGrow2")>>>;

	using AboutTabCol = mk::VBox<mk::Id("tabAboutCol"),
		mk::Card<mk::Id("aboutCard"), AboutCol>,
		mk::Spacer<mk::Id("aboutPageFill")>>;

	// ============================ 页签容器 ============================

	// 每个页签内容都包一层 ScrollArea（新版 TabBar 说明：内容超出按矩形裁剪、不滚动）
	using GeneralTab = mk::VBox<mk::Id("tabGeneralWrap"),
		mk::ScrollArea<mk::Id("generalScroll"), GeneralCol>>;
	using GenerateTab = mk::VBox<mk::Id("tabGenerateWrap"),
		mk::ScrollArea<mk::Id("genScroll"), GenerateCol>>;
	using SliceTab = mk::VBox<mk::Id("tabSliceWrap"),
		mk::ScrollArea<mk::Id("sliceScroll"), SliceTabCol>>;
		using LookTab = mk::VBox<mk::Id("tabLookWrap"),
		mk::ScrollArea<mk::Id("lookScroll"), LookTabCol>>;
	using AboutTab = mk::VBox<mk::Id("tabAboutWrap"),
		mk::ScrollArea<mk::Id("aboutScroll"), AboutTabCol>>;

	using Tabs = mk::TabBar<mk::Id("setTabs"),
		mk::Tab<mk::Id("tabGeneral"), GeneralTab>,
		mk::Tab<mk::Id("tabModel"), ModelLoadTab>,
		mk::Tab<mk::Id("tabGenerate"), GenerateTab>,
		mk::Tab<mk::Id("tabSlice"), SliceTab>,
		mk::Tab<mk::Id("tabLook"), LookTab>,
		mk::Tab<mk::Id("tabAbout"), AboutTab>>;

	using Root = mk::VBox<mk::Id("settingsRoot"), Tabs>;

	Root root;
	mk::ChromeSlot chromeSlot{};   // 内嵌状态槽（方案 A）

	// 数值镜像（ImGui 控件绑定 float*/int*，cfg 里是 double）
	bool show_generate_tab = false;   // 生成参数已合并到「声音克隆」页，设置页不再重复
	float scale_percent = 100.0f;
	float min_conf = 30.0f;
	float vad_pad = 0.02f;
	float vad_gap = 0.15f;
	float vad_min = 0.25f;
	int encoder_index = 0;

	// —— 模型扫描缓存 ——
	ModelStatus model;
	bool model_valid = false;
	std::string model_dir;
	int model_encoder = -1;
	EngineState::State model_engine = EngineState::State::Idle;
	int model_tick = 30;

	// —— 模型加载卡（龙猫 / GSV / RVC 区块状态）缓存 ——
	std::vector<ModelFileInfo> ml_longcat_blocks;
	std::vector<ModelFileInfo> ml_gsv_blocks;
	std::vector<ModelFileInfo> ml_rvc_blocks;
	bool ml_valid = false;
	float device_scroll = 0.0f;
	void draw_device_matrix(const Rect& area);
	std::string ml_key;
	int ml_tick = 30;

	explicit SettingsPage(App& a);
	void draw(const Rect& r);
};

// ============================================================================
// 运行日志页（mkui 控件树 + ChildRegion 渲染回调）
// ============================================================================

struct LogPage {
	static constexpr auto id = mk::Id("logPage");

	App* app = nullptr;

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

	explicit LogPage(App& a);
	void draw(const Rect& r);
};

// 页面集合见 ui/pages_all.h（pages.h 只放公共小件与已完成页面，避免与 page_*.h 循环包含）

// 应用钩子：由 main 注入（主题 / 字号 / 关闭），页面不持有窗口
struct AppHooks {
	std::function<void(bool light)> apply_theme;
	std::function<void(float scale)> apply_font_scale;
	std::function<void()> request_close;
	std::function<void()> save_settings;
	std::function<void()> save_layout;    // 窗口位置/尺寸（窗口存活时周期保存）
};
AppHooks& hooks();

} // namespace voc::ui
