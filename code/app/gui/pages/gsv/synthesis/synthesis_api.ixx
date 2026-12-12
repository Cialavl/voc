export module voc.gui.pages.gsv.synthesis;
import std;
import mkui;
import voc.gui.desktop_state;
export import voc.gui.components;
export import voc.gui.pages.gsv.data_tools.annotation.page_gsv_annotation;
export import voc.gui.pages.gsv.data_tools.dataset.page_gsv_prepare;
export import voc.gui.pages.gsv.data_tools.enhancement.page_gsv_enhance;
export import voc.gui.pages.gsv.data_tools.slicing.page_gsv_slice;
export import voc.gui.pages.gsv.data_tools.transcription.page_gsv_asr;
export import voc.gui.pages.gsv.training.page_gsv_training;
export import voc.gui.shared_page_layout_templates.form_with_results;
export import voc.workflows.assets.models;

export extern "C++" {

namespace voc::ui {

struct GsvSynthesisPageLayout {
	// 采样参数行：左侧固定宽标签 + 右侧滑条（数值显示在滑条内，避免再占一行）
	using TopKRow = mk::HBox<mk::Id("gsvTopKRow"),
		mk::Label<mk::Id("gsvTopKLabel")>,
		mk::SliderInt<mk::Id("gsvTopK")>>;
	using TopPRow = mk::HBox<mk::Id("gsvTopPRow"),
		mk::Label<mk::Id("gsvTopPLabel")>,
		mk::SliderF<mk::Id("gsvTopP")>>;
	using TemperatureRow = mk::HBox<mk::Id("gsvTemperatureRow"),
		mk::Label<mk::Id("gsvTemperatureLabel")>,
		mk::SliderF<mk::Id("gsvTemperature")>>;
	using RepetitionRow = mk::HBox<mk::Id("gsvRepetitionRow"),
		mk::Label<mk::Id("gsvRepetitionLabel")>,
		mk::SliderF<mk::Id("gsvRepetition")>>;
	using FragmentRow = mk::HBox<mk::Id("gsvFragmentRow"),
		mk::Label<mk::Id("gsvFragmentLabel")>,
		mk::SliderF<mk::Id("gsvFragment")>>;
	using SpeedRow = mk::HBox<mk::Id("gsvSpeedRow"),
		mk::Label<mk::Id("gsvSpeedLabel")>,
		mk::SliderF<mk::Id("gsvSpeed")>>;
	using SeedRow = mk::HBox<mk::Id("gsvSeedRow"),
		mk::Label<mk::Id("gsvSeedLabel")>,
		mk::SliderInt<mk::Id("gsvSeed")>>;

	// —— 官方 TTS.run / WebUI 高级参数（INTEGRATION G19/G20/G23/G24/G25；默认折叠）——
	using BatchRow = mk::HBox<mk::Id("gsvBatchRow"),
		mk::Label<mk::Id("gsvBatchLabel")>, mk::SliderInt<mk::Id("gsvBatchSize")>,
		mk::Label<mk::Id("gsvBatchThrLabel")>, mk::SliderF<mk::Id("gsvBatchThreshold")>>;
	using BatchToggleRow = mk::HBox<mk::Id("gsvBatchToggleRow"),
		mk::CheckBox<mk::Id("gsvSplitBucket")>,
		mk::CheckBox<mk::Id("gsvReturnFragment")>,
		mk::CheckBox<mk::Id("gsvSemanticStream")>,
		mk::CheckBox<mk::Id("gsvFlashAttention")>,
		mk::CheckBox<mk::Id("gsvCudaGraph")>>;
	using CacheDitRow = mk::HBox<mk::Id("gsvCacheDitRow"),
		mk::Label<mk::Id("gsvCacheDitLabel")>, mk::Combo<mk::Id("gsvCacheDit")>>;
	using CacheDitParamsRow = mk::HBox<mk::Id("gsvCacheDitParamsRow"),
		mk::Label<mk::Id("gsvCacheFnLabel")>, mk::SliderInt<mk::Id("gsvCacheFn")>,
		mk::Label<mk::Id("gsvCacheThrLabel")>, mk::SliderF<mk::Id("gsvCacheThr")>>;
	using CacheDitParamsRow2 = mk::HBox<mk::Id("gsvCacheDitParamsRow2"),
		mk::Label<mk::Id("gsvCacheWarmupLabel")>, mk::SliderInt<mk::Id("gsvCacheWarmup")>,
		mk::Label<mk::Id("gsvCacheDsLabel")>, mk::SliderInt<mk::Id("gsvCacheDs")>>;
	using AdvancedCol = mk::VBox<mk::Id("gsvAdvancedCol"),
		BatchRow, BatchToggleRow, CacheDitRow, CacheDitParamsRow, CacheDitParamsRow2>;
	using Advanced = mk::Collapsing<mk::Id("gsvAdvanced"), AdvancedCol>;

	using ModeRow = mk::HBox<mk::Id("gsvModeRow"),
		mk::Label<mk::Id("gsvVersionLabel")>,
		mk::Combo<mk::Id("gsvVersion")>,
		mk::Label<mk::Id("gsvDeviceLabel")>,
		mk::Combo<mk::Id("gsvDevice")>>;

	using Fp16Row = mk::HBox<mk::Id("gsvFp16Row"),
		mk::Label<mk::Id("gsvFp16Label")>,
		mk::Combo<mk::Id("gsvFp16")>>;
	using LanguageRow = mk::HBox<mk::Id("gsvLanguageRow"),
		mk::Label<mk::Id("gsvLanguageLabel")>, mk::Combo<mk::Id("gsvLanguage")>,
		mk::Label<mk::Id("gsvRefLanguageLabel")>, mk::Combo<mk::Id("gsvRefLanguage")>>;

	using SplitRow = mk::HBox<mk::Id("gsvSplitRow"),
		mk::Label<mk::Id("gsvSplitLabel")>,
		mk::Combo<mk::Id("gsvSplit")>,
		mk::Label<mk::Id("gsvStepsLabel")>,
		mk::Combo<mk::Id("gsvSteps")>,
		mk::Label<mk::Id("gsvCfgLabel")>,
		mk::Combo<mk::Id("gsvCfg")>>;

	using Actions = mk::HBox<mk::Id("gsvActions"),
		mk::Button<mk::Id("gsvRun")>,
		mk::Button<mk::Id("gsvCancel")>,
		mk::Button<mk::Id("gsvOpenOut")>>;

	using WeightRow = mk::HBox<mk::Id("gsvWeightRow"),
		mk::Combo<mk::Id("gsvWeightType")>,
		PathRow<mk::Id("gsvWeightFile")>>;
	// —— 权重目录枚举（官方 config.py:100-135 的「扫描权重目录生成下拉」；与手选文件双入口）——
	using WeightPickRow = mk::HBox<mk::Id("gsvWeightPickRow"),
		mk::Combo<mk::Id("gsvWeightPreset")>,
		mk::Button<mk::Id("gsvWeightRefresh")>>;

	using ParamsCol = mk::VBox<mk::Id("gsvParamsCol"),
		SectionTitle<mk::Id("gsvParamsTitle")>,
		PathRow<mk::Id("gsvModels")>,
		WeightRow,
		WeightPickRow,
		ModeRow,
		Fp16Row,
		LanguageRow,
		PathRow<mk::Id("gsvRef")>,
		mk::Label<mk::Id("gsvRefTextLabel")>,
		mk::InputTextString<mk::Id("gsvRefText")>,
		mk::Label<mk::Id("gsvTextLabel")>,
		mk::TextWrapped<mk::Id("gsvTextSummary")>,
		SplitRow,
		TopKRow,
		TopPRow,
		TemperatureRow,
		RepetitionRow,
		FragmentRow,
		SpeedRow,
		SeedRow,
		Advanced,
		mk::TextWrapped<mk::Id("gsvHint")>,
		mk::Spacer<mk::Id("gsvParamsFill")>>;

	using DoneRow = mk::HBox<mk::Id("gsvDoneRow"),
		mk::Button<mk::Id("gsvPlay")>,
		mk::Button<mk::Id("gsvOpenDir")>>;

	using ParamsBody = FormWithResults<mk::Id("gsvParamsBody"), mk::Id("gsvParamsScroll"), ParamsCol, Actions, DoneRow>;

	// 「待合成文本」子界面：独立的全宽编辑页，进入后隐藏参数/状态两列，避免长文本挤在参数卡里。
	using TextEditorActions = mk::HBox<mk::Id("gsvTextEditorActions"),
		mk::Button<mk::Id("gsvTextEditorClear")>,
		mk::Button<mk::Id("gsvTextEditorPaste")>,
		mk::Spacer<mk::Id("gsvTextEditorActionsGrow")>,
		mk::Button<mk::Id("gsvTextEditorDone")>>;
	using TextEditorHead = mk::HBox<mk::Id("gsvTextEditorHead"),
		SectionTitle<mk::Id("gsvTextEditorTitle")>,
		mk::Spacer<mk::Id("gsvTextEditorHeadGrow")>,
		mk::Label<mk::Id("gsvTextEditorCount")>>;
	using TextEditorCol = mk::VBox<mk::Id("gsvTextEditorCol"),
		TextEditorHead,
		mk::InputTextMultiline<mk::Id("gsvTextEditorInput"), 8192>,
		TextEditorActions>;
	using TextEditorCard = mk::Card<mk::Id("gsvTextEditorCard"), TextEditorCol>;

	// 语音合成页内的两个 Tab：合成参数 / 待合成文本
	using SynthTabs = mk::HBox<mk::Id("gsvSynthTabs"),
		mk::Button<mk::Id("gsvSynthParamsTab")>,
		mk::Button<mk::Id("gsvSynthTextTab")>>;

	using Root = mk::HBox<mk::Id("gsvRoot"),
		mk::Card<mk::Id("gsvParamsCard"), ParamsBody>>;

};

} // namespace voc::ui

// GPT-SoVITS v5 语音合成页（mkui/wg2 控件树）
//
// 结构：根 HBox = 左卡（模型/参考音/文本/采样参数/操作）
//                + 右卡（进度 / 阶段 / 结果 / 日志）。
// 引擎来自 gsv_cpp 的 gsv_engine（进程内静态库，后台线程 gsv::Runner）。
//
// 页面只负责：路径选择（文件对话框）、文本编辑、采样参数滑条、按钮事件、状态展示；
// 加载/参考音编码/生成的状态机在 DesktopApp::start_gsv()/poll_gsv()（app.cpp）。
//
// 采样参数（与官方 WebUI/API 对齐）：
//   top_k / top_p / temperature / repetition_penalty / speed / fragment_interval / seed 直接可调；
//   sample_steps / cfg_rate 在 CFM 采样时生效，默认项映射到 Request 的 0 / NaN。

namespace voc::ui {

struct GsvPage {
	static constexpr auto id = mk::Id("gsvPage");

	DesktopApp* app = nullptr;

	// Combo 的绑定值（shadow）：0 = v5turbo，1 = v5dev；split 0..5 = cut0..cut5
	// steps: 0 = 模型默认，1..4 = 4/8/16/32 步；cfg: 0 = 模型默认，1..3 = 0/1.0/1.3
	int version_index = 0;
	int split_index = 5;
	int device_index = 0;
	int steps_index = 0;
	int cfg_index = 0;
	int language_index = 0;
	int reference_language_index = 0;
	// fp16 三态：0 = auto（默认），1 = on，2 = off（映射 cfg.gsv_use_fp16 字符串，持久化）
	int fp16_index = 0;
	int applied_version_index_ = -1;
	int applied_split_index_ = -1;
	int applied_device_index_ = -1;
	int applied_steps_index_ = -1;
	int applied_cfg_index_ = -1;
	int applied_language_index_ = -1;
	int applied_reference_language_index_ = -1;
	int applied_fp16_index_ = -1;

	int cache_dit_index_ = 0;            // cache-dit 下拉 shadow（off/auto/f4/f8/f16）
	int cache_dit_applied_ = -1;
	int weight_index = 0;
	std::vector<std::string> weight_preset_labels_;      // 下拉显示文本
	std::vector<const char*> weight_preset_ptrs_;        // Combo 需要的 const char* 数组
	std::vector<std::string> weight_preset_paths_;       // 对应路径（空 = 不指定，用模型包默认）
	int weight_preset_index_ = 0;                       // Combo 当前索引（写回 cfg 路径）
	int weight_preset_applied_ = -1;
	int weight_preset_type_ = -1;                       // 上次枚举对应的权重类型（切换时重扫）
	bool rescan_weight_candidates_ = false;             // 「刷新」按钮：下一帧重扫权重目录
	std::string weight_preset_root_;                    // 上次枚举对应的 gsv_root（工程移动后重扫）

	GsvSynthesisPageLayout::Root root;
	GsvSynthesisPageLayout::SynthTabs synth_tabs_;
	GsvSynthesisPageLayout::TextEditorCard text_editor_;
	int synth_tab_ = 0;   // 0 = 合成参数，1 = 待合成文本
	using DataViews = mk::HBox<mk::Id("gsvDataViews"), mk::Button<mk::Id("gsvSliceView")>,
		mk::Button<mk::Id("gsvUvrView")>, mk::Button<mk::Id("gsvDenoiseView")>,
		mk::Button<mk::Id("gsvAsrView")>, mk::Button<mk::Id("gsvAnnotationView")>,
		mk::Button<mk::Id("gsvPrepareView")>>;
	DataViews data_views;
	GsvSlicePanel slice_panel;
	GsvEnhancePanel enhance_panel;
	GsvAsrPanel asr_panel;
	GsvAnnotationPanel annotation_panel;
	GsvPreparePanel prepare_panel;
	GsvTrainingPanel training_panel;
	enum class View { Synthesis, Data, Training };
	View view = View::Synthesis;
	enum class DataTool { Slice, Uvr, Denoise, Asr, Annotation, Prepare };
	DataTool data_tool = DataTool::Slice;
	Mk::wg2::ChromeSlot chromeSlot{};

	explicit GsvPage(DesktopApp& a);
	void draw(const Rect& r);
	void leave();
	void rescan_weights(DesktopApp& a);
    void poll_weights(DesktopApp& a);
    std::string weight_preset_models_, weight_preset_training_base_;
    bool scanning_weights_ = false;
    tasks::Latest<std::vector<assets::WeightCandidate>> weight_scan_;
    struct ReferenceCheck {
        std::string path;
        gsv::Status status;
    };
    tasks::Latest<ReferenceCheck> reference_check_;
    std::optional<std::string> reference_project_;
    std::uint64_t reference_request_ = 0;
    bool checking_reference_ = false;
    void cancel_reference_check();
    void poll_reference_check(DesktopApp& a);
	void select_weight(DesktopApp& a, int type, const std::string& picked);
};

} // namespace voc::ui

}
