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

	// ============================ 常规：路径 ============================

	using PathsCol = mk::VBox<mk::Id("pathsCol"),
		SectionTitle<mk::Id("pathsHead")>,
		PathRow<mk::Id("rowRoot")>,
		PathRow<mk::Id("rowVoices")>,
		PathRow<mk::Id("rowOut")>,
		PathRow<mk::Id("rowCfg")>,
		mk::HBox<mk::Id("pathsActions"),
			mk::Button<mk::Id("rescan")>,
			mk::Spacer<mk::Id("actionsGrow")>>,
		mk::Label<mk::Id("pathsTip")>,
		mk::Spacer<mk::Id("pathsFill")>>;

	using GeneralCol = mk::VBox<mk::Id("tabGeneralCol"),
		mk::Card<mk::Id("pathsCard"), PathsCol>,
		mk::Spacer<mk::Id("generalFill")>>;

	// 设置只维护一组路径和设备控件。业务切换仅改变可见性，扫描结果由工作流提供。
	enum Business { Clone, Synthesis, Conversion, Recognition, Enhancement, BusinessCount };
	int business = Clone;
	std::array<bool, BusinessCount> expanded{};
	std::array<bool, BusinessCount> had_issues{};
	int primary_device = 0, secondary_device = 0;

	using BusinessNav = mk::VBox<mk::Id("businessNav"),
		mk::Button<mk::Id("clone")>,
		mk::Button<mk::Id("synthesis")>,
		mk::Button<mk::Id("conversion")>,
		mk::Button<mk::Id("recognition")>,
		mk::Button<mk::Id("enhancement")>,
		mk::Spacer<mk::Id("navFill")>>;

	template<mk::FixedString Id>
	using DeviceRow = mk::HBox<Id, mk::Label<mk::Id("deviceLabel")>,
		mk::Spacer<mk::Id("deviceFill")>, mk::Combo<mk::Id("deviceChoice")>>;

	using ModelFiles = mk::VBox<mk::Id("files"),
		ModelFileRow<mk::Id("file0")>, ModelFileRow<mk::Id("file1")>,
		ModelFileRow<mk::Id("file2")>, ModelFileRow<mk::Id("file3")>,
		ModelFileRow<mk::Id("file4")>, ModelFileRow<mk::Id("file5")>,
		ModelFileRow<mk::Id("file6")>, ModelFileRow<mk::Id("file7")>>;

	using ModelLoadCol = mk::VBox<mk::Id("modelLoadCol"),
		mk::HBox<mk::Id("modelTitle"),
			SectionTitle<mk::Id("heading")>, mk::Spacer<mk::Id("titleGrow")>,
			mk::Button<mk::Id("restore")>>,
		PathRow<mk::Id("mlRowLongcat")>,
		PathRow<mk::Id("mlRowGsvModels")>,
		PathRow<mk::Id("mlRowGsvFrontend")>,
		PathRow<mk::Id("mlRowRvcRoot")>,
		PathRow<mk::Id("mlRowRvcModel")>,
		PathRow<mk::Id("mlRowRvcIndex")>,
		PathRow<mk::Id("sliceWhisper")>,
		PathRow<mk::Id("mlRowGsvUvr")>,
		InfoRow<mk::Id("fixedDevice")>,
		DeviceRow<mk::Id("deviceMain")>,
		PathRow<mk::Id("sliceVad")>,
		PathRow<mk::Id("sliceCtc")>,
		PathRow<mk::Id("denoise")>,
		DeviceRow<mk::Id("deviceExtra")>,
		PathRow<mk::Id("mlRowGsvTrainingBase")>,
		mk::HBox<mk::Id("summary"),
			mk::Label<mk::Id("status")>, mk::Spacer<mk::Id("statusGrow")>,
			mk::Button<mk::Id("details")>>,
		ModelFiles,
		mk::Label<mk::Id("hint")>,
		mk::ProgressBar<mk::Id("modelsBar")>,
		mk::HBox<mk::Id("modelsActions"),
			mk::Button<mk::Id("modelRescan")>, mk::Spacer<mk::Id("actionGrow")>,
			mk::Button<mk::Id("modelLoad")>, mk::Button<mk::Id("modelUnload")>>>;

	using ModelLoadTabCol = mk::VBox<mk::Id("tabModelCol"),
		mk::Card<mk::Id("modelLoadCard"), ModelLoadCol>,
		mk::Spacer<mk::Id("modelPageFill")>>;
	using ModelLoadTab = mk::VBox<mk::Id("tabModelWrap"),
		mk::Combo<mk::Id("businessPicker")>,
		mk::HBox<mk::Id("modelBody"), BusinessNav,
			mk::ScrollArea<mk::Id("modelScroll"), ModelLoadTabCol>>>;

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
		mk::Button<mk::Id("sliceModels")>,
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
	using SliceTab = mk::VBox<mk::Id("tabSliceWrap"),
		mk::ScrollArea<mk::Id("sliceScroll"), SliceTabCol>>;
		using LookTab = mk::VBox<mk::Id("tabLookWrap"),
		mk::ScrollArea<mk::Id("lookScroll"), LookTabCol>>;
	using AboutTab = mk::VBox<mk::Id("tabAboutWrap"),
		mk::ScrollArea<mk::Id("aboutScroll"), AboutTabCol>>;

	using Tabs = mk::TabBar<mk::Id("setTabs"),
		mk::Tab<mk::Id("tabGeneral"), GeneralTab>,
		mk::Tab<mk::Id("tabModel"), ModelLoadTab>,
		mk::Tab<mk::Id("tabSlice"), SliceTab>,
		mk::Tab<mk::Id("tabLook"), LookTab>,
		mk::Tab<mk::Id("tabAbout"), AboutTab>,
		mk::TabItemButton<mk::Id("save")>>;

	using Root = mk::VBox<mk::Id("settingsRoot"), Tabs>;

	Root root;
	mk::ChromeSlot chromeSlot{};   // 内嵌状态槽（方案 A）

	// 数值镜像（ImGui 控件绑定 float*/int*，cfg 里是 double）
	float scale_percent = 100.0f;
	float min_conf = 30.0f;
	float vad_pad = 0.02f;
	float vad_gap = 0.15f;
	float vad_min = 0.25f;
	explicit SettingsPage(DesktopApp& a);
	void draw(const Rect& r);
};

} // namespace voc::ui

}
