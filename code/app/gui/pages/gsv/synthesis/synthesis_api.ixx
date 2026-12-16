export module voc.gui.pages.gsv.synthesis;
import std;
export import voc.workflows.gsv;
import mkui;
import voc.gui.pages.gsv.gsv_i18n;
export import voc.gui.components;
export import voc.gui.pages.gsv.data_tools.annotation.page_gsv_annotation;
export import voc.gui.pages.gsv.data_tools.dataset.page_gsv_prepare;
export import voc.gui.pages.gsv.data_tools.enhancement.page_gsv_enhance;
export import voc.gui.pages.gsv.data_tools.slicing.page_gsv_slice;
export import voc.gui.pages.gsv.data_tools.transcription.page_gsv_asr;
export import voc.gui.pages.gsv.training.page_gsv_training;
export import voc.workflows.assets.models;

export extern "C++" {

namespace voc::ui {

namespace gsv_ui {
using namespace Mk::ui;
using Mk::ui::button;
using Mk::ui::card;

inline auto topKRowUI() {
    return row("gsvTopKRow"_id).children(
        label("gsvTopKLabel"_id, ""),
        sliderInt("gsvTopK"_id));
}

inline auto topPRowUI() {
    return row("gsvTopPRow"_id).children(label("gsvTopPLabel"_id, ""), sliderF("gsvTopP"_id));
}

inline auto temperatureRowUI() {
    return row("gsvTemperatureRow"_id).children(
        label("gsvTemperatureLabel"_id, ""),
        sliderF("gsvTemperature"_id));
}

inline auto repetitionRowUI() {
    return row("gsvRepetitionRow"_id).children(
        label("gsvRepetitionLabel"_id, ""),
        sliderF("gsvRepetition"_id));
}

inline auto fragmentRowUI() {
    return row("gsvFragmentRow"_id).children(
        label("gsvFragmentLabel"_id, ""),
        sliderF("gsvFragment"_id));
}

inline auto speedRowUI() {
    return row("gsvSpeedRow"_id).children(
        label("gsvSpeedLabel"_id, ""),
        sliderF("gsvSpeed"_id));
}

inline auto seedRowUI() {
    return row("gsvSeedRow"_id).children(
        label("gsvSeedLabel"_id, ""),
        sliderInt("gsvSeed"_id));
}

inline auto batchRowUI() {
    return row("gsvBatchRow"_id).children(
        label("gsvBatchLabel"_id, ""),
        sliderInt("gsvBatchSize"_id),
        label("gsvBatchThrLabel"_id, ""),
        sliderF("gsvBatchThreshold"_id));
}

inline auto batchToggleRowUI() {
    return row("gsvBatchToggleRow"_id).children(
        checkBox("gsvSplitBucket"_id),
        checkBox("gsvReturnFragment"_id),
        checkBox("gsvSemanticStream"_id),
        checkBox("gsvFlashAttention"_id),
        checkBox("gsvCudaGraph"_id));
}

inline auto cacheDitRowUI() {
    return row("gsvCacheDitRow"_id).children(
        label("gsvCacheDitLabel"_id, "cache-dit"),
        combo("gsvCacheDit"_id));
}

inline auto cacheDitParamsRowUI() {
    return row("gsvCacheDitParamsRow"_id).children(
        label("gsvCacheFnLabel"_id, ""),
        sliderInt("gsvCacheFn"_id),
        label("gsvCacheThrLabel"_id, ""),
        sliderF("gsvCacheThr"_id));
}

inline auto cacheDitParamsRow2UI() {
    return row("gsvCacheDitParamsRow2"_id).children(
        label("gsvCacheWarmupLabel"_id, ""),
        sliderInt("gsvCacheWarmup"_id),
        label("gsvCacheDsLabel"_id, ""),
        sliderInt("gsvCacheDs"_id));
}

inline auto advancedColUI() {
    return column("gsvAdvancedCol"_id).children(
        batchRowUI(),
        batchToggleRowUI(),
        cacheDitRowUI(),
        cacheDitParamsRowUI(),
        cacheDitParamsRow2UI());
}

inline auto advancedUI() {
    return collapsing("gsvAdvanced"_id, advancedColUI());
}

inline auto modeRowUI() {
    return row("gsvModeRow"_id).children(
        label("gsvVersionLabel"_id, ""),
        combo("gsvVersion"_id),
        label("gsvDeviceLabel"_id, ""),
        combo("gsvDevice"_id));
}

inline auto fp16RowUI() {
    return row("gsvFp16Row"_id).children(label("gsvFp16Label"_id, ""), combo("gsvFp16"_id));
}

inline auto languageRowUI() {
    return row("gsvLanguageRow"_id).children(
        label("gsvLanguageLabel"_id, ""),
        combo("gsvLanguage"_id),
        label("gsvRefLanguageLabel"_id, ""),
        combo("gsvRefLanguage"_id));
}

inline auto splitRowUI() {
    return row("gsvSplitRow"_id).children(
        label("gsvSplitLabel"_id, ""),
        combo("gsvSplit"_id));
}

inline auto samplingRowUI() {
    return row("gsvSamplingRow"_id).children(
        label("gsvStepsLabel"_id, ""),
        combo("gsvSteps"_id),
        label("gsvCfgLabel"_id, ""),
        combo("gsvCfg"_id));
}

inline auto actionsUI() {
    return row("gsvActions"_id).children(
        button("gsvRun"_id, gsv_caption("开始生成", "合成语音")),
        button("gsvCancel"_id, gsv_caption("取消", "终止合成")),
        button("gsvOpenOut"_id, gsv_caption("输出目录", "输出文件夹路径")));
}

inline auto weightRowUI() {
    return row("gsvWeightRow"_id).children(
        combo("gsvWeightType"_id),
        customWidget("gsvWeightFile"_id, [] { return PathRow{}; }));
}

inline auto weightPickRowUI() {
    return row("gsvWeightPickRow"_id).children(
        combo("gsvWeightPreset"_id),
        button("gsvWeightRefresh"_id, gsv_caption("刷新", "刷新模型路径")));
}

inline auto paramsColUI() {
    return column("gsvParamsCol"_id).children(
        customWidget("gsvParamsTitle"_id, [] { return SectionTitle{}; }),
        customWidget("gsvModels"_id, [] { return PathRow{}; }),
        weightRowUI(),
        weightPickRowUI(),
        modeRowUI(),
        fp16RowUI(),
        languageRowUI(),
        customWidget("gsvRef"_id, [] { return PathRow{}; }),
        label("gsvRefTextLabel"_id, gsv_caption("参考文本（与参考音频内容一致）", "参考音频的文本")),
        inputTextString("gsvRefText"_id),
        label("gsvTextLabel"_id, gsv_caption("待合成文本", "需要合成的文本")),
        textWrapped("gsvTextSummary"_id),
        splitRowUI(),
        samplingRowUI(),
        topKRowUI(),
        topPRowUI(),
        temperatureRowUI(),
        repetitionRowUI(),
        fragmentRowUI(),
        speedRowUI(),
        seedRowUI(),
        advancedUI(),
        textWrapped("gsvHint"_id),
        spacer("gsvParamsFill"_id));
}

inline auto doneRowUI() {
    return row("gsvDoneRow"_id).children(button("gsvPlay"_id, gsv_caption("试听结果")), button("gsvOpenDir"_id, gsv_caption("打开输出目录")));
}

inline auto paramsBodyUI() {
    return column("gsvParamsBody"_id).children(scroll("gsvParamsScroll"_id, paramsColUI()),
        actionsUI(),
        doneRowUI());
}

inline auto textEditorActionsUI() {
    return row("gsvTextEditorActions"_id).children(
        button("gsvTextEditorClear"_id, gsv_caption("清空")),
        button("gsvTextEditorPaste"_id, gsv_caption("粘贴")),
        button("copyText"_id, "复制全文"),
        spacer("gsvTextEditorActionsGrow"_id),
        button("gsvTextEditorDone"_id, gsv_caption("返回参数")));
}

inline auto textEditorHeadUI() {
    return row("gsvTextEditorHead"_id).children(
        customWidget("gsvTextEditorTitle"_id, [] { return SectionTitle{}; }),
        spacer("gsvTextEditorHeadGrow"_id),
        label("gsvTextEditorCount"_id, ""));
}

inline constexpr std::size_t text_capacity = 8192;

inline auto textEditorColUI() {
    return column("gsvTextEditorCol"_id).children(
        textEditorHeadUI(),
        widget<mk::InputTextMultiline<"gsvTextEditorInput", text_capacity>>(),
        scroll("fullText"_id, textWrapped("textContent"_id)),
        textEditorActionsUI());
}

inline auto textEditorCardUI() {
    return card("gsvTextEditorCard"_id).child(textEditorColUI());
}

inline auto synthTabsUI() {
    return row("gsvSynthTabs"_id).children(
        button("gsvSynthParamsTab"_id, gsv_caption("合成参数")),
        button("gsvSynthTextTab"_id, gsv_caption("待合成文本", "编辑需要合成的文本")));
}

inline auto layout() {
    return row("gsvRoot"_id).children(card("gsvParamsCard"_id).child(paramsBodyUI()));
}

inline auto dataViewsUI() {
    return row("gsvDataViews"_id).children(
        button("gsvSliceView"_id, gsv_caption("音频切片", "语音切分")),
        button("gsvUvrView"_id, "UVR5"),
        button("gsvDenoiseView"_id, gsv_caption("降噪", "语音降噪")),
        button("gsvAsrView"_id, gsv_caption("语音识别", "语音识别")),
        button("gsvAnnotationView"_id, gsv_caption("标注校对", "语音文本校对标注工具")),
        button("gsvPrepareView"_id, gsv_caption("数据集准备", "训练集格式化工具")));
}

inline auto tools(voc::GsvSynthesis& app, DialogService& dialogs, AnnotationEditor& annotation, AnnotationDialog& write_back) {
    return overlay("gsvTools"_id).margin(0).children(
        component("annotation"_id, GsvAnnotationPanel{app.settings, annotation, write_back}).connect(dialogs),
        component("prepare"_id, GsvPreparePanel{app.settings}).connect(dialogs),
        component("enhance"_id, GsvEnhancePanel{app.settings}).connect(dialogs),
        component("slice"_id, GsvSlicePanel{app.settings}).connect(dialogs),
        component("asr"_id, GsvAsrPanel{app.settings}).connect(dialogs),
        component("training"_id, GsvTrainingPanel{app}).connect(dialogs));
}
} // namespace gsv_ui

struct GsvPage {
    static constexpr int destination = screen::Gsv;
    PageStatus status();
    Monitor monitor() const;

    voc::GsvSynthesis synthesis;
    DialogService& dialogs;
    AnnotationEditor& annotation;

    GsvPage(WorkspaceSettings& prefs, OutputHistory& history, DialogService& files, AnnotationEditor& editor)
        : synthesis(prefs, history), dialogs(files), annotation(editor) {}
    mk::Motion progress;
    void notify(const auto& signal) { synthesis.notify(signal); }
    void poll(bool completed) {
        if (completed || synthesis.gsv_training_busy()) synthesis.poll_training();
        if (completed || synthesis.gsv_busy()) synthesis.poll_gsv();
    }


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

	decltype(Mk::ui::part(gsv_ui::layout())) root{gsv_ui::layout()};
	decltype(Mk::ui::part(gsv_ui::synthTabsUI())) synth_tabs_{gsv_ui::synthTabsUI()};
	decltype(Mk::ui::part(gsv_ui::textEditorCardUI())) text_editor_{gsv_ui::textEditorCardUI()};
	int synth_tab_ = 0;   // 0 = 合成参数，1 = 待合成文本
	decltype(Mk::ui::part(gsv_ui::dataViewsUI())) data_views{gsv_ui::dataViewsUI()};
    AnnotationDialog write_back{annotationDialogUI()};
    decltype(Mk::ui::part(gsv_ui::tools(synthesis, dialogs, annotation, write_back))) panels{
        gsv_ui::tools(synthesis, dialogs, annotation, write_back)};
    GsvAnnotationPanel& annotation_panel = panels["annotation"_id];
    GsvPreparePanel& prepare_panel = panels["prepare"_id];
    GsvEnhancePanel& enhance_panel = panels["enhance"_id];
    GsvSlicePanel& slice_panel = panels["slice"_id];
    GsvAsrPanel& asr_panel = panels["asr"_id];
    GsvTrainingPanel& training_panel = panels["training"_id];
	enum class View { Synthesis, Data, Training };
	View view = View::Synthesis;
	enum class DataTool { Slice, Uvr, Denoise, Asr, Annotation, Prepare };
	DataTool data_tool = DataTool::Slice;
	Mk::wg2::ChromeSlot chromeSlot{};

    void visitChildren(auto visit) {
        visit(root);
        visit(synth_tabs_);
        visit(text_editor_);
        visit(data_views);
        visit(panels);
        visit(write_back);
    }

    void select_view(int index) {
        view = index == 1 ? View::Data : index == 2 ? View::Training : View::Synthesis;
        synth_tab_ = 0;
    }
    void init();
    void load_defaults();
	void draw(const Rect& r);
	void leave();
	void rescan_weights(voc::GsvSynthesis& a);
    void poll_weights(voc::GsvSynthesis& a);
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
    void poll_reference_check(voc::GsvSynthesis& a);
	void select_weight(voc::GsvSynthesis& a, int type, const std::string& picked);
};

} // namespace voc::ui

}
