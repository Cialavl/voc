export module voc.gui.pages.longcat.clone.page_studio;
import std;
import mkui;
import voc.gui.desktop_state;
export import voc.gui.components;

export extern "C++" {

// 声音克隆页：台词、音色与结果组成编辑区；参数与输出共用页签，运行区独立。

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
	// 文本变化回调：页面构造时挂到 DesktopApp.script，用户输入时触发（程序改动由 setText 同步）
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

	DesktopApp* app = nullptr;
	// Combo 的绑定值（shadow）：只有用户在下拉里真正改动才回写 app.cfg.encoder 并 invalidate_engine，
	// 避免 app 内部回退编码器（如 mean 文件缺失时）被误判成用户修改。
	int encoder_index = 0;
	int voice_index = -1;
	std::size_t voice_revision = 0;
	std::string last_voice;
	std::vector<std::string> recent_voices, voice_dirs;

	// ============================ 左列 ============================

	// —— 台词脚本卡：标题 + 打开 / 示例 + 多行编辑区（占位提示）+ 底部元信息 / 清空 / 粘贴 ——
	using ScriptHead = mk::HBox<mk::Id("scriptHead"),
		SectionTitle<mk::Id("scriptTitle")>,
		mk::Spacer<mk::Id("scriptHeadGrow")>,
		mk::Button<mk::Id("openTxt")>,
		mk::Button<mk::Id("sampleText")>>;

	using ScriptFoot = mk::HBox<mk::Id("scriptFoot"),
		mk::Label<mk::Id("scriptMeta")>,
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
		mk::SearchCombo<mk::Id("voicePicker")>,
		mk::Button<mk::Id("refreshVoices")>,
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

    using Controls = mk::TabBar<mk::Id("studioControls"),
        mk::Tab<mk::Id("synthesisTab"), mk::ScrollArea<mk::Id("parameterScroll"),
            mk::Card<mk::Id("paramsCard"), ParamsCol>>>,
        mk::Tab<mk::Id("outputTab"), mk::ScrollArea<mk::Id("outputScroll"),
            mk::Card<mk::Id("outputCard"), OutputCol>>>>;
    using RightCol = mk::VBox<mk::Id("studioRight"), Controls,
        mk::Card<mk::Id("runCard"), RunCol>>;
    int compact_view = 0;

	// 根：左右两列（列宽 setStretch 近似 2.4 : 1.0）
	using Root = mk::HBox<mk::Id("studioRoot"), LeftCol, RightCol>;

	Root root;
	Mk::wg2::ChromeSlot chromeSlot{};   // 内嵌状态槽（方案 A）

	explicit StudioPage(DesktopApp& a);
	void draw(const Rect& r);

};

} // namespace voc::ui

}
