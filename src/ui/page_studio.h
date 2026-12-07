#pragma once
// 工作台页（mkui/wg2 控件树）
//
// 结构：根 HBox = 左 VBox（台词卡 / 当前音色卡 / 最近生成卡）+ 右 VBox（参数卡 / 输出卡 / 运行卡）。
// 布局与控件全部走 mkui；头像 / 徽章 / 最近生成行 / 阶段条 / 模型状态行等自绘只出现在
// ChildRegion.body 渲染回调里（回调内复用 ui/widgets.h 的绘制函数）。
// Card 没有 at()：按 root.at<Id(...)>() 逐层取引用，页面对象持久持有控件树。
//
// 本轮（工作台美化）：
//   - 台词编辑器换成 ScriptEditor 组合控件：内部 InputTextMultiline + 空文本占位提示；
//   - 运行卡模型区：状态点 + 模型摘要 +「加载模型 / 重新加载」+「卸载」/ 加载进度
//     （ProgressBar + 百分比 + 阶段）/ 失败原因（TextWrapped）/ 缺文件提示（model_status().issues[0]）；
//   - 六张卡片统一 pages.h 的 style_card；参数卡拉近标签行与控件（paramsCol.spacing ≈ 0.3em，
//     组间用固定高 Spacer 留白）。
// 迁移前实现见 out/backup/ui-pre-mkui-20261115/pages_studio.cpp
#include "ui/pages.h"

#include <functional>
#include <string>

namespace voc::ui {

// ============================================================================
// 台词编辑器：多行输入 + 空文本占位提示
// ============================================================================
// root = VBox<InputTextMultiline>：占位提示只在「文本为空且未聚焦」时画在编辑器矩形内
// （不参与布局、不影响命中）；hint/policy 全部转发 root，页面照旧给 stretch 吃满卡片剩余高度。
struct ScriptEditor {
	static constexpr auto id = mk::Id("scriptEdit");

	using Field = mk::InputTextMultiline<mk::Id("scriptEditInput"), 16384>;
	using Root = mk::VBox<mk::Id("scriptEditorRoot"), Field>;

	Root root;
	Mk::wg2::ChromeSlot chromeSlot{};   // 内嵌状态槽（方案 A）
	// 文本变化回调：页面构造时挂到 App.script，用户输入时触发（程序改动由 setText 同步）
	std::function<void(const std::string&)> onChange;

	ScriptEditor();

	std::string text() const { return root.at<mk::Id("scriptEditInput")>().c_str(); }
	void setText(const std::string& value) { root.at<mk::Id("scriptEditInput")>().setText(value); }

	mk::Size hint(const mk::Size& avail) const { return mk::hintOf(root, avail); }
	mk::Policy policy() const { return mk::policyOf(root); }

	void draw(const Rect& r);
};

struct StudioPage {
	static constexpr auto id = mk::Id("studioPage");

	App* app = nullptr;
	// Combo 的绑定值（shadow）：只有用户在下拉里真正改动才回写 app.cfg.encoder 并 invalidate_engine，
	// 避免 app 内部回退编码器（如 mean 文件缺失时）被误判成用户修改。
	int encoder_index = 0;

	// ============================ 左列 ============================

	// —— 台词脚本卡：标题 + 打开 / 示例 + 多行编辑区（占位提示）+ 底部元信息 / 清空 / 粘贴 ——
	using ScriptHead = mk::HBox<mk::Id("scriptHead"),
		SectionTitle<mk::Id("scriptTitle")>,
		mk::Spacer<mk::Id("scriptHeadGrow")>,
		mk::Button<mk::Id("openTxt")>,
		mk::Button<mk::Id("sampleText")>>;

	using ScriptFoot = mk::HBox<mk::Id("scriptFoot"),
		mk::Label<mk::Id("scriptMeta")>,
		mk::Label<mk::Id("scriptHint")>,
		mk::Spacer<mk::Id("scriptFootGrow")>,
		mk::Button<mk::Id("clearText")>,
		mk::Button<mk::Id("pasteText")>>;

	// 多行编辑区持 16384 容量缓冲（app.init 的台词上限 14000）：onChange 回写 app.script，
	// 外部改动（打开 / 示例 / 清空 / 粘贴 / 拖入）由 draw 开头 setText 同步。
	using ScriptCol = mk::VBox<mk::Id("scriptCol"),
		ScriptHead,
		ScriptEditor,
		ScriptFoot>;

	// —— 当前音色卡：标题行（试听 / 更换）+ 自绘信息区（头像 / 名称 / chips / 参考台词）——
	using VoiceHead = mk::HBox<mk::Id("voiceHead"),
		mk::Label<mk::Id("voiceHeadLabel")>,
		mk::Spacer<mk::Id("voiceHeadGrow")>,
		mk::Button<mk::Id("previewVoice")>,
		mk::Button<mk::Id("gotoLibrary")>>;

	using VoiceCol = mk::VBox<mk::Id("voiceCol"),
		VoiceHead,
		mk::ChildRegion<mk::Id("voiceBody")>>;

	// —— 最近生成卡：标题行（全部记录 →）+ 自绘列表行 ——
	using RecentHead = mk::HBox<mk::Id("recentHead"),
		SectionTitle<mk::Id("recentTitle")>,
		mk::Spacer<mk::Id("recentHeadGrow")>,
		mk::TextLink<mk::Id("allResults")>>;

	using RecentCol = mk::VBox<mk::Id("recentCol"),
		RecentHead,
		mk::ChildRegion<mk::Id("recentBody")>,
		mk::Label<mk::Id("recentEmpty")>>;

	// ============================ 右列 ============================

	// —— 生成参数卡 ——
	// 每行 = 标签行（左标签 + 右数值）+ 全宽控件（控件自身不显示标签/数值，恢复旧版排版）；
	// 组与组之间插一个固定高 Spacer（paramsCol.spacing 收紧到 0.28em，组间另留白）。
	using StepsHead = mk::HBox<mk::Id("stepsHead"),
		mk::Label<mk::Id("stepsLabel")>,
		mk::Spacer<mk::Id("stepsGrow")>,
		mk::Label<mk::Id("stepsValue")>>;
	using GuideHead = mk::HBox<mk::Id("guideHead"),
		mk::Label<mk::Id("guideLabel")>,
		mk::Spacer<mk::Id("guideGrow")>,
		mk::Label<mk::Id("guideValue")>>;
	using MethodHead = mk::HBox<mk::Id("methodHead"),
		mk::Label<mk::Id("methodLabel")>,
		mk::Spacer<mk::Id("methodGrow")>,
		mk::Label<mk::Id("methodValue")>>;
	using EncoderHead = mk::HBox<mk::Id("encoderHead"),
		mk::Label<mk::Id("encoderLabel")>,
		mk::Spacer<mk::Id("encoderGrow")>,
		mk::Label<mk::Id("encoderValue")>>;

	using ParamsCol = mk::VBox<mk::Id("paramsCol"),
		SectionTitle<mk::Id("paramsTitle")>,
		StepsHead,
		mk::SliderInt<mk::Id("steps")>,
		mk::Spacer<mk::Id("paramsGapA")>,
		GuideHead,
		mk::SliderF<mk::Id("guidance")>,
		mk::Spacer<mk::Id("paramsGapB")>,
		MethodHead,
		mk::HBox<mk::Id("methodRow"),
			mk::Button<mk::Id("methodApg")>,
			mk::Button<mk::Id("methodCfg")>>,
		mk::Spacer<mk::Id("paramsGapC")>,
		EncoderHead,
		mk::Combo<mk::Id("encoder")>,
		mk::Spacer<mk::Id("paramsFill")>>;

	// —— 输出文件卡 ——
	using OutputCol = mk::VBox<mk::Id("outputCol"),
		SectionTitle<mk::Id("outputTitle")>,
		mk::InputTextString<mk::Id("outName")>,
		mk::EllipsisLabel<mk::Id("outPath")>,
		mk::Spacer<mk::Id("outputFill")>>;

	// —— 运行卡：状态徽标 / 模型行 / 加载进度 / 开始·取消 / 完成·失败·提示 / 阶段条 ——
	using RunHead = mk::HBox<mk::Id("runHead"),
		SectionTitle<mk::Id("runTitle")>,
		mk::Spacer<mk::Id("runHeadGrow")>,
		mk::ChildRegion<mk::Id("runStateChip")>>;

	// 模型行：状态点 + 两行摘要（modelInfo 自绘）+「加载模型 / 重新加载」+ 就绪时「卸载」
	using ModelRow = mk::HBox<mk::Id("modelRow"),
		mk::ChildRegion<mk::Id("modelInfo")>,
		mk::Button<mk::Id("modelLoad")>,
		mk::Button<mk::Id("modelUnload")>>;

	// 加载进度行：阶段文案（左）+ 百分比（右）；进度条 overlay 同步显示百分比
	using LoadRow = mk::HBox<mk::Id("loadRow"),
		mk::Label<mk::Id("loadStage")>,
		mk::Spacer<mk::Id("loadGrow")>,
		mk::Label<mk::Id("loadPct")>>;

	using RunActionRow = mk::HBox<mk::Id("runActionRow"),
		mk::Button<mk::Id("startRun")>,
		mk::Button<mk::Id("cancelRun")>>;

	using DoneRow = mk::HBox<mk::Id("doneRow"),
		mk::Button<mk::Id("playLast")>,
		mk::Button<mk::Id("openFolder")>>;

	using RunPhaseRow = mk::HBox<mk::Id("runPhaseRow"),
		mk::Label<mk::Id("runPhase")>,
		mk::Spacer<mk::Id("phaseGrow")>,
		mk::Label<mk::Id("runPct")>>;

	using RunCol = mk::VBox<mk::Id("runCol"),
		RunHead,
		ModelRow,
		LoadRow,
		mk::ProgressBar<mk::Id("loadBar")>,
		mk::Label<mk::Id("modelSub")>,
		mk::TextWrapped<mk::Id("modelIssue")>,
		mk::TextWrapped<mk::Id("modelError")>,
		RunActionRow,
		DoneRow,
		RunPhaseRow,
		mk::ProgressBar<mk::Id("runBar")>,
		mk::Label<mk::Id("runInfo")>,
		mk::Label<mk::Id("doneLine")>,
		mk::Label<mk::Id("failTitle")>,
		mk::TextWrapped<mk::Id("failMsg")>,
		mk::Label<mk::Id("hintA")>,
		mk::Label<mk::Id("hintB")>,
		mk::ChildRegion<mk::Id("stageBody")>>;

	using LeftCol = mk::VBox<mk::Id("studioLeft"),
		mk::Card<mk::Id("scriptCard"), ScriptCol>,
		mk::Card<mk::Id("voiceCard"), VoiceCol>,
		mk::Card<mk::Id("recentCard"), RecentCol>>;

	using RightCol = mk::VBox<mk::Id("studioRight"),
		mk::Card<mk::Id("paramsCard"), ParamsCol>,
		mk::Card<mk::Id("outputCard"), OutputCol>,
		mk::Card<mk::Id("runCard"), RunCol>>;

	// 根：左右两列（列宽 setStretch 近似 2.4 : 1.0）
	using Root = mk::HBox<mk::Id("studioRoot"), LeftCol, RightCol>;

	Root root;
	Mk::wg2::ChromeSlot chromeSlot{};   // 内嵌状态槽（方案 A）

	// —— 模型目录扫描快照 ——
	// model_status() 要遍历目录 + stat 每个模型文件，不能每帧扫：
	// 每 ~30 帧、模型目录变化或引擎状态切换时刷新一次（其余帧复用快照）。
	ModelStatus model_scan_{};
	std::string model_scan_dir_;
	EngineState::State model_scan_engine_state_ = EngineState::State::Idle;
	unsigned int model_scan_frame_ = 0;
	bool model_scan_valid_ = false;

	explicit StudioPage(App& a);
	void draw(const Rect& r);

private:
	const ModelStatus& refresh_model_scan(App& a);
};

} // namespace voc::ui
