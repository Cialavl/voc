export module voc.gui.pages.system.settings.page;
import std;
import mkui;
import voc.gui.desktop_state;
export import voc.gui.components;

export extern "C++" {

namespace voc::ui {

struct SettingsPage {
	static constexpr auto id = mk::Id("settingsPage");

	DesktopApp* app = nullptr;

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

	float device_scroll = 0.0f;
	void draw_device_matrix(const Rect& area);

	explicit SettingsPage(DesktopApp& a);
	void draw(const Rect& r);
};

} // namespace voc::ui

}
