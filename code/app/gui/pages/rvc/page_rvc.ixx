export module voc.gui.pages.rvc.page_rvc;
import std;
import mkui;
import voc.gui.desktop_state;
export import voc.gui.components;

export extern "C++" {

// RVC 变声页（mkui/wg2 控件树）
//
// 结构：根 HBox = 左卡（页签：转换 / 模型工具）+ 右卡（进度 / 阶段 / 结果 / 日志）。
//   · 「转换」页签：输入（文件或目录，目录走批量）、RVC 包/模型/索引、推理参数、批量选项、操作；
//   · 「模型工具」页签：官方 merge / extract-small（两个模型融合、提取小模型），后台线程执行。
// 引擎来自 backend/models/torch/rvc/common（合并自 rvc_cpp）：进程内离线推理，后台线程跑 RvcRunner / RvcModelToolRunner。
//
// 页面只负责：路径选择（文件对话框）、参数滑条、按钮事件、状态展示；
// 转换流程在 DesktopApp::start_rvc()/poll_rvc()，模型工具在 DesktopApp::start_rvc_model_tool()/poll_rvc_model_tool()
// （app.cpp），模型加载与推理/工具实现在 rvc_runner.*。

namespace voc::ui {

struct RvcPage {
	static constexpr auto id = mk::Id("rvcPage");

	DesktopApp* app = nullptr;

	int device_index = 0;
	// f0 提取方法下拉：0 = rmvpe（默认）, 1 = pm（Praat AC 移植）
	int f0_index = 0;
	int applied_f0_index_ = -1;
	// 输出格式下拉：0=WAV16（默认）/1=WAV24/2=WAV32f/3=FLAC/4=MP3/5=M4A（映射到 cfg.rvc_output_format）
	int format_index = 0;
	int applied_format_index_ = -1;
	// 半精度三态下拉：0=auto / 1=on / 2=off（映射 cfg.rvc_use_fp16 字符串）
	int half_mode_index_ = 0;
	int applied_half_mode_index_ = -1;

	// —— 多说话人（speaker_info）：模型切换时读取一次，有声明时用下拉，否则用 0..min(n_spk-1,109) 滑条 ——
	std::string speakers_model_path_;                 // 已加载说话人信息对应的模型路径（缓存键）
	bool speakers_loading_ = false;
	std::string speakers_error_;                      // 读取模型失败时的提示（页面展示）
	int speaker_count_ = 0;                           // 模型 n_spk（emb_g 行数）
	std::vector<voc::RvcSpeakerEntry> speakers_;      // speaker_info 规范化结果（可能为空）
	std::vector<std::string> speaker_items_;          // Combo 显示文本
	std::vector<const char*> speaker_item_ptrs_;      // Combo 需要的 const char* 数组（指向 speaker_items_）
	int speaker_index = 0;                            // Combo 当前索引（映射到 cfg.rvc_sid）
	int applied_speaker_index_ = -1;

	// —— 模型工具（merge / extract-small）页面状态：路径/比例/下拉 shadow ——
	std::string tool_model_a_;
	std::string tool_model_b_;
	std::string tool_merge_out_;
	std::string tool_info_out_;
	std::string tool_info_;
	std::string tool_extract_model_;
	std::string tool_extract_out_;
	float tool_alpha_ = 0.5f;
	bool tool_force_ = false;
	int tool_sr_index_ = 0;        // 0=自动, 1=32k, 2=40k, 3=48k
	int tool_f0_index_ = 0;        // 0=自动, 1=f0=0, 2=f0=1
	int tool_version_index_ = 0;   // 0=自动, 1=v1, 2=v2
	// merge 的 sr/f0/version/info（官方 process_ckpt merge 的完整参数；C++ CLI 同名）
	int tool_merge_sr_index_ = 0;
	int tool_merge_f0_index_ = 0;
	int tool_merge_version_index_ = 0;
	std::string tool_merge_info_;
	// extract-small 的 info / no-half（官方 process_ckpt extract_small_model）
	std::string tool_extract_info_;
	bool tool_extract_no_half_ = false;

	// ============================ 左列：转换页签 ============================

	using PitchHead = mk::HBox<mk::Id("rvcPitchHead"),
		mk::Label<mk::Id("rvcPitchLabel")>>;
	using IndexHead = mk::HBox<mk::Id("rvcIndexHead"),
		mk::Label<mk::Id("rvcIndexLabel")>,
		mk::Spacer<mk::Id("rvcIndexGrow")>,
		mk::Label<mk::Id("rvcIndexValue")>>;
	using ProtectHead = mk::HBox<mk::Id("rvcProtectHead"),
		mk::Label<mk::Id("rvcProtectLabel")>,
		mk::Spacer<mk::Id("rvcProtectGrow")>,
		mk::Label<mk::Id("rvcProtectValue")>>;
	using RmsHead = mk::HBox<mk::Id("rvcRmsHead"),
		mk::Label<mk::Id("rvcRmsLabel")>,
		mk::Spacer<mk::Id("rvcRmsGrow")>,
		mk::Label<mk::Id("rvcRmsValue")>>;
	using SidHead = mk::HBox<mk::Id("rvcSidHead"),
		mk::Label<mk::Id("rvcSidLabel")>,
		mk::Spacer<mk::Id("rvcSidGrow")>,
		mk::Label<mk::Id("rvcSidValue")>>;
	using F0Head = mk::HBox<mk::Id("rvcF0Head"),
		mk::Label<mk::Id("rvcF0Label")>,
		mk::Spacer<mk::Id("rvcF0Grow")>>;
	using ResampleHead = mk::HBox<mk::Id("rvcResampleHead"),
		mk::Label<mk::Id("rvcResampleLabel")>,
		mk::Spacer<mk::Id("rvcResampleGrow")>>;
	using DeviceHead = mk::HBox<mk::Id("rvcDeviceHead"),
		mk::Label<mk::Id("rvcDeviceLabel")>,
		mk::Spacer<mk::Id("rvcDeviceGrow")>>;
	using FormatHead = mk::HBox<mk::Id("rvcFormatHead"),
		mk::Label<mk::Id("rvcFormatLabel")>,
		mk::Spacer<mk::Id("rvcFormatGrow")>>;
	using BitrateHead = mk::HBox<mk::Id("rvcBitrateHead"),
		mk::Label<mk::Id("rvcBitrateLabel")>,
		mk::Spacer<mk::Id("rvcBitrateGrow")>,
		mk::Label<mk::Id("rvcBitrateValue")>>;
	using SpeakerHead = mk::HBox<mk::Id("rvcSpeakerHead"),
		mk::Label<mk::Id("rvcSpeakerLabel")>,
		mk::Spacer<mk::Id("rvcSpeakerGrow")>,
		mk::Label<mk::Id("rvcSpeakerValue")>>;
	// 半精度三态（与官方 get_device_dtype_sm 对齐）：auto / on / off
	using HalfHead = mk::HBox<mk::Id("rvcHalfHead"),
		mk::Label<mk::Id("rvcHalfLabel")>,
		mk::Spacer<mk::Id("rvcHalfGrow")>>;
	// —— 推理进阶（默认折叠；对应 CLI --seed / --device cuda:N / --x-pad 等 / --probe-formats）——
	using SeedRow = mk::HBox<mk::Id("rvcSeedRow"),
		mk::Label<mk::Id("rvcSeedLabel")>, mk::SliderInt<mk::Id("rvcSeed")>>;
	using CudaIndexRow = mk::HBox<mk::Id("rvcCudaIndexRow"),
		mk::Label<mk::Id("rvcCudaIndexLabel")>, mk::SliderInt<mk::Id("rvcCudaIndex")>>;
	using XSegRow1 = mk::HBox<mk::Id("rvcXSegRow1"),
		mk::Label<mk::Id("rvcXPadLabel")>, mk::SliderInt<mk::Id("rvcXPad")>,
		mk::Label<mk::Id("rvcXQueryLabel")>, mk::SliderInt<mk::Id("rvcXQuery")>>;
	using XSegRow2 = mk::HBox<mk::Id("rvcXSegRow2"),
		mk::Label<mk::Id("rvcXCenterLabel")>, mk::SliderInt<mk::Id("rvcXCenter")>,
		mk::Label<mk::Id("rvcXMaxLabel")>, mk::SliderInt<mk::Id("rvcXMax")>>;
	using ProbeRow = mk::HBox<mk::Id("rvcProbeRow"),
		mk::Button<mk::Id("rvcProbeFormats")>,
		mk::Spacer<mk::Id("rvcProbeGrow")>>;
	using AdvancedCol = mk::VBox<mk::Id("rvcAdvancedCol"),
		SeedRow, CudaIndexRow, XSegRow1, XSegRow2, ProbeRow>;
	using Advanced = mk::Collapsing<mk::Id("rvcAdvanced"), AdvancedCol>;

	using Actions = mk::HBox<mk::Id("rvcActions"),
		mk::Button<mk::Id("rvcRun")>,
		mk::Button<mk::Id("rvcCancel")>,
		mk::Button<mk::Id("rvcOpenOut")>>;
	using BatchOutput = mk::HBox<mk::Id("rvcBatchOutput"),
		mk::InputTextString<mk::Id("rvcBatchOutputPath")>,
		mk::Button<mk::Id("rvcBatchOutputBrowse")>>;
	using ConvertMode = mk::HBox<mk::Id("rvcConvertMode"),
		mk::Button<mk::Id("rvcSingleMode")>, mk::Button<mk::Id("rvcBatchMode")>>;
	using ModelMenu = mk::HBox<mk::Id("rvcModelMenu"),
		mk::Combo<mk::Id("rvcModelPreset")>, mk::Button<mk::Id("rvcModelRefresh")>,
		mk::Button<mk::Id("rvcModelUnload")>>;

	using ConvertCol = mk::VBox<mk::Id("rvcConvertCol"),
		SectionTitle<mk::Id("rvcParamsTitle")>,
		mk::Spacer<mk::Id("rvcHeadGap")>,
		ModelMenu,
		PathRow<mk::Id("rvcModel")>,
		ConvertMode,
		PathRow<mk::Id("rvcInput")>,
		mk::CheckBox<mk::Id("rvcRecursive")>,
		mk::CheckBox<mk::Id("rvcOverwrite")>,
		mk::Button<mk::Id("rvcPickDir")>,
		BatchOutput,
		PathRow<mk::Id("rvcRoot")>,
		PathRow<mk::Id("rvcIndex")>,
		PitchHead,
		mk::InputInt<mk::Id("rvcPitch")>,
		F0Head,
		mk::Combo<mk::Id("rvcF0")>,
		IndexHead,
		mk::SliderF<mk::Id("rvcIndexRate")>,
		ProtectHead,
		mk::SliderF<mk::Id("rvcProtect")>,
		RmsHead,
		mk::SliderF<mk::Id("rvcRmsMix")>,
		SidHead,
		mk::SliderInt<mk::Id("rvcSid")>,
		SpeakerHead,
		mk::Combo<mk::Id("rvcSpeaker")>,
		ResampleHead,
		mk::SliderInt<mk::Id("rvcResample")>,
		DeviceHead,
		mk::Combo<mk::Id("rvcDevice")>,
		HalfHead,
		mk::Combo<mk::Id("rvcHalfMode")>,
		FormatHead,
		mk::Combo<mk::Id("rvcFormat")>,
		BitrateHead,
		mk::SliderInt<mk::Id("rvcBitrate")>,
		Advanced,
		mk::Label<mk::Id("rvcHint")>,
		mk::Spacer<mk::Id("rvcParamsFill")>,
		Actions>;

	using ConvertTab = mk::VBox<mk::Id("rvcConvertTabWrap"),
		mk::ScrollArea<mk::Id("rvcConvertScroll"), ConvertCol>>;

	// ============================ 左列：模型工具页签 ============================

	using AlphaHead = mk::HBox<mk::Id("rvcToolAlphaHead"),
		mk::Label<mk::Id("rvcToolAlphaLabel")>,
		mk::Spacer<mk::Id("rvcToolAlphaGrow")>,
		mk::Label<mk::Id("rvcToolAlphaValue")>>;
	using ExtractSrHead = mk::HBox<mk::Id("rvcToolSrHead"),
		mk::Label<mk::Id("rvcToolSrLabel")>,
		mk::Spacer<mk::Id("rvcToolSrGrow")>>;
	using ExtractF0Head = mk::HBox<mk::Id("rvcToolF0Head"),
		mk::Label<mk::Id("rvcToolF0Label")>,
		mk::Spacer<mk::Id("rvcToolF0Grow")>>;
	using ExtractVersionHead = mk::HBox<mk::Id("rvcToolVersionHead"),
		mk::Label<mk::Id("rvcToolVersionLabel")>,
		mk::Spacer<mk::Id("rvcToolVersionGrow")>>;
	using MergeSrHead = mk::HBox<mk::Id("rvcToolMergeSrHead"),
		mk::Label<mk::Id("rvcToolMergeSrLabel")>,
		mk::Spacer<mk::Id("rvcToolMergeSrGrow")>>;
	using MergeF0Head = mk::HBox<mk::Id("rvcToolMergeF0Head"),
		mk::Label<mk::Id("rvcToolMergeF0Label")>,
		mk::Spacer<mk::Id("rvcToolMergeF0Grow")>>;
	using MergeVersionHead = mk::HBox<mk::Id("rvcToolMergeVersionHead"),
		mk::Label<mk::Id("rvcToolMergeVersionLabel")>,
		mk::Spacer<mk::Id("rvcToolMergeVersionGrow")>>;
	using ToolActions = mk::HBox<mk::Id("rvcToolActions"),
		mk::Button<mk::Id("rvcToolMergeRun")>,
		mk::Button<mk::Id("rvcToolExtractRun")>,
		mk::Button<mk::Id("rvcToolCancel")>>;

	using ToolInfoActions = mk::HBox<mk::Id("rvcToolInfoActions"),
		mk::Button<mk::Id("rvcToolShowInfo")>,
		mk::Button<mk::Id("rvcToolChangeInfo")>>;

	using MergeToolBody = mk::VBox<mk::Id("rvcMergeToolBody"),
		PathRow<mk::Id("rvcToolA")>,
		PathRow<mk::Id("rvcToolB")>,
		AlphaHead,
		mk::SliderF<mk::Id("rvcToolAlpha")>,
		MergeSrHead,
		mk::Combo<mk::Id("rvcToolMergeSr")>,
		MergeF0Head,
		mk::Combo<mk::Id("rvcToolMergeF0")>,
		MergeVersionHead,
		mk::Combo<mk::Id("rvcToolMergeVersion")>,
		mk::Label<mk::Id("rvcToolMergeInfoLabel")>,
		mk::InputTextString<mk::Id("rvcToolMergeInfo")>,
		mk::Label<mk::Id("rvcToolMergeOutLabel")>,
		mk::InputTextString<mk::Id("rvcToolMergeOut")>,
		mk::CheckBox<mk::Id("rvcToolForce")>>;

	using ExtractToolBody = mk::VBox<mk::Id("rvcExtractToolBody"),
		PathRow<mk::Id("rvcToolExtractModel")>,
		ExtractSrHead,
		mk::Combo<mk::Id("rvcToolSr")>,
		ExtractF0Head,
		mk::Combo<mk::Id("rvcToolF0")>,
		ExtractVersionHead,
		mk::Combo<mk::Id("rvcToolVersion")>,
		mk::Label<mk::Id("rvcToolExtractInfoLabel")>,
		mk::InputTextString<mk::Id("rvcToolExtractInfo")>,
		mk::CheckBox<mk::Id("rvcToolExtractNoHalf")>,
		mk::Label<mk::Id("rvcToolExtractOutLabel")>,
		mk::InputTextString<mk::Id("rvcToolExtractOut")>>;

	using InfoToolBody = mk::VBox<mk::Id("rvcInfoToolBody"),
		mk::InputTextString<mk::Id("rvcToolInfo")>,
		mk::InputTextString<mk::Id("rvcToolInfoOut")>,
		ToolInfoActions>;

	using MergeToolGroup = mk::Collapsing<mk::Id("rvcMergeGroup"), MergeToolBody>;
	using ExtractToolGroup = mk::Collapsing<mk::Id("rvcExtractGroup"), ExtractToolBody>;
	using InfoToolGroup = mk::Collapsing<mk::Id("rvcInfoGroup"), InfoToolBody>;

	using ToolCol = mk::VBox<mk::Id("rvcToolCol"),
		SectionTitle<mk::Id("rvcToolTitle")>,
		MergeToolGroup,
		ExtractToolGroup,
		InfoToolGroup,
		mk::Label<mk::Id("rvcToolHint")>,
		ToolActions,
		mk::Spacer<mk::Id("rvcToolFill")>>;

	using ToolTab = mk::VBox<mk::Id("rvcToolTabWrap"),
		mk::ScrollArea<mk::Id("rvcToolScroll"), ToolCol>>;

	using SeparationActions = mk::HBox<mk::Id("rvcSepActions"),
		mk::Button<mk::Id("rvcSepStart")>, mk::Button<mk::Id("rvcSepStop")>>;
	template<mk::FixedString Row, mk::FixedString Field>
	using SeparationChoice = mk::HBox<Row, mk::Label<mk::Id("caption")>, mk::Combo<Field>>;
	using SeparationCol = mk::VBox<mk::Id("rvcSepCol"),
		SectionTitle<mk::Id("rvcSepTitle")>,
		PathRow<mk::Id("rvcSepInput")>, mk::Button<mk::Id("rvcSepInputDir")>,
		SeparationChoice<mk::Id("rvcSepPresetRow"), mk::Id("rvcSepPreset")>, mk::Label<mk::Id("rvcSepModelInfo")>, PathRow<mk::Id("rvcSepModels")>,
		PathRow<mk::Id("rvcSepWeights")>, PathRow<mk::Id("rvcSepYaml")>,
		PathRow<mk::Id("rvcSepPrimary")>, PathRow<mk::Id("rvcSepSecondary")>,
		SeparationChoice<mk::Id("rvcSepDeviceRow"), mk::Id("rvcSepDevice")>,
		SeparationChoice<mk::Id("rvcSepFormatRow"), mk::Id("rvcSepFormat")>,
		mk::SliderInt<mk::Id("rvcSepBitrate")>, SeparationActions>;
	using SeparationTab = mk::VBox<mk::Id("rvcSepWrap"),
		mk::ScrollArea<mk::Id("rvcSepScroll"), SeparationCol>>;
	using FaqTab = mk::VBox<mk::Id("rvcFaqWrap"),
		mk::ScrollArea<mk::Id("rvcFaqScroll"), mk::TextWrapped<mk::Id("rvcFaqText")>>>;

	// ============================ 左卡：内容容器（切换由侧栏导航驱动） ============================

	// 转换 / 模型工具 / 音源分离 / 常见问题 已在侧栏 RVC 分组里，页面内不再重复页签条。
	// 每个页面包一层固定 Id 容器，侧栏通过 rvc_tab_index 切换，只显示当前页。
	using ConvertPage = mk::VBox<mk::Id("rvcTabConvert"), ConvertTab>;
	using ToolPage = mk::VBox<mk::Id("rvcTabTools"), ToolTab>;
	using SepPage = mk::VBox<mk::Id("rvcTabSep"), SeparationTab>;
	using FaqPage = mk::VBox<mk::Id("rvcTabFaq"), FaqTab>;
	using ParamsCol = mk::VBox<mk::Id("rvcParamsCol"),
		ConvertPage, ToolPage, SepPage, FaqPage>;

	// ============================ 右列：只保留结果操作条；状态统一在底部状态栏 ============================

	using DoneRow = mk::HBox<mk::Id("rvcDoneRow"),
		mk::Button<mk::Id("rvcPlay")>,
		mk::Button<mk::Id("rvcOpenDir")>>;

	// 固定底部操作条：按钮含义随侧栏子页面切换（转换/模型工具/音源分离）
	using Footer = mk::HBox<mk::Id("rvcFooter"),
		mk::Button<mk::Id("rvcFooterPrimary")>,
		mk::Button<mk::Id("rvcFooterSecondary")>,
		mk::Button<mk::Id("rvcFooterCancel")>>;

	using ParamsBody = mk::VBox<mk::Id("rvcParamsBody"), ParamsCol, DoneRow, Footer>;

	using Root = mk::HBox<mk::Id("rvcRoot"),
		mk::Card<mk::Id("rvcParamsCard"), ParamsBody>>;

	Root root;
	Mk::wg2::ChromeSlot chromeSlot{};   // 内嵌状态槽（方案 A）

	explicit RvcPage(DesktopApp& a);
	void draw(const Rect& r);

private:
    void setup_conversion(ConvertCol& col);
    void setup_model_tools(ToolCol& tools);
    void setup_faq(mk::TextWrapped<mk::Id("rvcFaqText")>& label);
	void switch_conversion_mode(bool batch);
	void refresh_inference_models();
    void poll_inference_models();
    bool scanning_catalog_ = false;
    tasks::Latest<std::vector<std::string>> catalog_scan_;
	void setup_separation(SeparationCol& col);
	void draw_separation(SeparationCol& col, float fs);
	void start_separation();

	bool batch_mode_ = false;
	std::string single_input_, batch_directory_;
	std::vector<std::string> batch_files_;
	std::string catalog_root_, catalog_model_;
	std::vector<std::string> catalog_paths_, catalog_labels_;
	std::vector<const char*> catalog_items_;
	int catalog_index_ = 0, applied_catalog_index_ = 0;

	std::string separation_input_, separation_models_, separation_weights_, separation_yaml_;
	std::vector<std::string> separation_inputs_;
	std::string separation_primary_, separation_secondary_;
	int separation_preset_ = 1, separation_device_ = 0, separation_format_ = 1, separation_bitrate_ = 320;
	std::vector<const char*> separation_preset_items_;
};

} // namespace voc::ui

}


extern "C++" {
namespace voc::ui::rvc_page {
inline constexpr const char* kInputFilters = "音频 (*.wav;*.wave;*.flac;*.mp3;*.m4a;*.aac;*.wma;*.mp4)";
inline constexpr const char* kInputPatterns = "*.wav;*.wave;*.flac;*.mp3;*.m4a;*.aac;*.wma;*.mp4";

Mk::wg2::WidgetStyle path_button_style(float fs);
}
}
