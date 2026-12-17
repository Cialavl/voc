export module voc.gui.pages.rvc.page_rvc;
import std;
export import voc.workflows.conversion;
import mkui;
import voc.inference.service.rvc.model_tools;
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

namespace voc::ui {

struct ConversionInput : PathField<> {
    RvcConversion::Source single, batch;
    bool batch_mode = false;
    auto& active() { return batch_mode ? batch : single; }
};

struct SeparationInput : LocalPath {
    std::vector<std::string> files;
};

struct SeparationModels : LocalPath {
    tasks::Latest<std::string> scan;
    std::string uvr, rvc;
    bool scanning = false;
    void refresh(const AppConfig& cfg);
};

struct SeparationPreset : mk::SearchCombo<"rvcSepPreset"> {
    int index = 1;
};

struct ModelPicker : mk::SearchCombo<"rvcModelPreset"> {
    tasks::Latest<std::vector<std::string>> scan;
    std::string directory, model;
    std::vector<std::string> paths;
    int index = 0;
    bool scanning = false;
    void reload(const AppConfig& cfg);
    void refresh(RvcConversion& conversion);
};

struct SpeakerPicker : mk::SearchCombo<"rvcSpeaker"> {
    tasks::Latest<std::expected<RvcModelSpeakerInfo, std::string>> read;
    std::string model, error;
    bool loading = false;
    int count = 0, index = 0;
    std::vector<int> ids;
    void refresh(AppConfig& cfg);
};

namespace rvc_ui {
using namespace Mk::ui;
using Mk::ui::button;
using Mk::ui::card;

inline auto pitchHeadUI() {
    return row("rvcPitchHead"_id).children(label("rvcPitchLabel"_id, "音高（半音）"));
}

inline auto indexHeadUI() {
    return row("rvcIndexHead"_id).children(
        label("rvcIndexLabel"_id, "索引混合率"),
        spacer("rvcIndexGrow"_id),
        label("rvcIndexValue"_id, ""));
}

inline auto protectHeadUI() {
    return row("rvcProtectHead"_id).children(
        label("rvcProtectLabel"_id, "清辅音保护"),
        spacer("rvcProtectGrow"_id),
        label("rvcProtectValue"_id, ""));
}

inline auto rmsHeadUI() {
    return row("rvcRmsHead"_id).children(
        label("rvcRmsLabel"_id, "RMS 混合"),
        spacer("rvcRmsGrow"_id),
        label("rvcRmsValue"_id, ""));
}

inline auto sidHeadUI() {
    return row("rvcSidHead"_id).children(
        label("rvcSidLabel"_id, "说话人 ID"),
        spacer("rvcSidGrow"_id),
        label("rvcSidValue"_id, ""));
}

inline auto f0HeadUI() {
    return row("rvcF0Head"_id).children(label("rvcF0Label"_id, "f0 提取方法"), spacer("rvcF0Grow"_id));
}

inline auto resampleHeadUI() {
    return row("rvcResampleHead"_id).children(
        label("rvcResampleLabel"_id, "输出采样率（0 为原采样率，16000 Hz 起生效）"),
        spacer("rvcResampleGrow"_id));
}

inline auto deviceHeadUI() {
    return row("rvcDeviceHead"_id).children(
        label("rvcDeviceLabel"_id, "推理设备"),
        spacer("rvcDeviceGrow"_id));
}

inline auto formatHeadUI() {
    return row("rvcFormatHead"_id).children(
        label("rvcFormatLabel"_id, "输出格式"),
        spacer("rvcFormatGrow"_id));
}

inline auto bitrateHeadUI() {
    return row("rvcBitrateHead"_id).children(
        label("rvcBitrateLabel"_id, "MP3/M4A 码率"),
        spacer("rvcBitrateGrow"_id),
        label("rvcBitrateValue"_id, ""));
}

inline auto speakerHeadUI() {
    return row("rvcSpeakerHead"_id).children(
        label("rvcSpeakerLabel"_id, "说话人"),
        spacer("rvcSpeakerGrow"_id),
        label("rvcSpeakerValue"_id, ""));
}

inline auto halfHeadUI() {
    return row("rvcHalfHead"_id).children(
        label("rvcHalfLabel"_id, "半精度 fp16（CUDA）"),
        spacer("rvcHalfGrow"_id));
}

inline auto seedRowUI() {
    return row("rvcSeedRow"_id).children(
        label("rvcSeedLabel"_id, ""),
        sliderInt("rvcSeed"_id));
}

inline auto cudaIndexRowUI() {
    return row("rvcCudaIndexRow"_id).children(
        label("rvcCudaIndexLabel"_id, ""),
        sliderInt("rvcCudaIndex"_id));
}

inline auto xSegRow1UI() {
    return row("rvcXSegRow1"_id).children(
        label("rvcXPadLabel"_id, ""),
        sliderInt("rvcXPad"_id),
        label("rvcXQueryLabel"_id, ""),
        sliderInt("rvcXQuery"_id));
}

inline auto xSegRow2UI() {
    return row("rvcXSegRow2"_id).children(
        label("rvcXCenterLabel"_id, ""),
        sliderInt("rvcXCenter"_id),
        label("rvcXMaxLabel"_id, ""),
        sliderInt("rvcXMax"_id));
}

inline auto probeRowUI() {
    return row("rvcProbeRow"_id).children(
        button("rvcProbeFormats"_id, "探测输出格式编码器（--probe-formats）"),
        spacer("rvcProbeGrow"_id));
}

inline auto advancedColUI() {
    return column("rvcAdvancedCol"_id).children(
        seedRowUI(),
        cudaIndexRowUI(),
        xSegRow1UI(),
        xSegRow2UI(),
        probeRowUI());
}

inline auto advancedUI() {
    return collapsing("rvcAdvanced"_id, advancedColUI());
}

inline auto actionsUI() {
    return row("rvcActions"_id).children(
        button("rvcRun"_id, "开始转换"),
        button("rvcOpenOut"_id, "输出目录"),
        button("rvcCancel"_id, "取消"));
}

inline auto batchOutputUI() {
    return row("rvcBatchOutput"_id).children(
        inputTextString("rvcBatchOutputPath"_id),
        button("rvcBatchOutputBrowse"_id, "选择输出目录"));
}

inline auto convertModeUI() {
    return row("rvcConvertMode"_id).children(
        button("rvcSingleMode"_id, "单次推理"),
        button("rvcBatchMode"_id, "批量推理"));
}

inline auto modelMenuUI() {
    return row("rvcModelMenu"_id).children(
        widget<ModelPicker>(),
        button("rvcModelRefresh"_id, "刷新音色"),
        button("rvcModelUnload"_id, "卸载音色"));
}

inline auto convertColUI() {
    return column("rvcConvertCol"_id).children(
        customWidget("rvcParamsTitle"_id, [] { return SectionTitle{}; }),
        spacer("rvcHeadGap"_id),
        modelMenuUI(),
        field_ui::pathUI("rvcModel"_id),
        convertModeUI(),
        customWidget("rvcInput"_id, [] { return ConversionInput{}; }),
        checkBox("rvcRecursive"_id),
        checkBox("rvcOverwrite"_id),
        button("rvcPickDir"_id, "选择输入目录（批量转换）"),
        batchOutputUI(),
        field_ui::pathUI("rvcRoot"_id),
        field_ui::pathUI("rvcIndex"_id),
        pitchHeadUI(),
        inputInt("rvcPitch"_id),
        f0HeadUI(),
        widget<Choice<"rvcF0">>(),
        indexHeadUI(),
        sliderF("rvcIndexRate"_id),
        protectHeadUI(),
        sliderF("rvcProtect"_id),
        rmsHeadUI(),
        sliderF("rvcRmsMix"_id),
        sidHeadUI(),
        sliderInt("rvcSid"_id),
        speakerHeadUI(),
        widget<SpeakerPicker>(),
        resampleHeadUI(),
        sliderInt("rvcResample"_id),
        deviceHeadUI(),
        widget<Choice<"rvcDevice">>(),
        halfHeadUI(),
        widget<Choice<"rvcHalfMode">>(),
        formatHeadUI(),
        widget<Choice<"rvcFormat">>(),
        bitrateHeadUI(),
        sliderInt("rvcBitrate"_id),
        advancedUI(),
        label("rvcHint"_id, ""),
        spacer("rvcParamsFill"_id));
}

inline auto convertTabUI() {
    return column("rvcConvertTabWrap"_id).children(scroll("rvcConvertScroll"_id, convertColUI()));
}

inline auto alphaHeadUI() {
    return row("rvcToolAlphaHead"_id).children(
        label("rvcToolAlphaLabel"_id, "融合比例 alpha（A 的权重）"),
        spacer("rvcToolAlphaGrow"_id),
        label("rvcToolAlphaValue"_id, ""));
}

inline auto extractSrHeadUI() {
    return row("rvcToolSrHead"_id).children(
        label("rvcToolSrLabel"_id, "目标采样率"),
        spacer("rvcToolSrGrow"_id));
}

inline auto extractF0HeadUI() {
    return row("rvcToolF0Head"_id).children(
        label("rvcToolF0Label"_id, "f0 结构"),
        spacer("rvcToolF0Grow"_id));
}

inline auto extractVersionHeadUI() {
    return row("rvcToolVersionHead"_id).children(
        label("rvcToolVersionLabel"_id, "版本"),
        spacer("rvcToolVersionGrow"_id));
}

inline auto mergeSrHeadUI() {
    return row("rvcToolMergeSrHead"_id).children(
        label("rvcToolMergeSrLabel"_id, "融合目标采样率"),
        spacer("rvcToolMergeSrGrow"_id));
}

inline auto mergeF0HeadUI() {
    return row("rvcToolMergeF0Head"_id).children(
        label("rvcToolMergeF0Label"_id, "融合 f0 结构"),
        spacer("rvcToolMergeF0Grow"_id));
}

inline auto mergeVersionHeadUI() {
    return row("rvcToolMergeVersionHead"_id).children(
        label("rvcToolMergeVersionLabel"_id, "融合版本"),
        spacer("rvcToolMergeVersionGrow"_id));
}

inline auto toolActionsUI() {
    return row("rvcToolActions"_id).children(
        button("rvcToolMergeRun"_id, "融合"),
        button("rvcToolExtractRun"_id, "提取小模型"),
        button("rvcToolCancel"_id, "取消"));
}

inline auto toolInfoActionsUI() {
    return row("rvcToolInfoActions"_id).children(
        button("rvcToolShowInfo"_id, "查看模型信息"),
        button("rvcToolChangeInfo"_id, "保存模型说明"));
}

inline auto mergeToolBodyUI() {
    return column("rvcMergeToolBody"_id).children(
        customWidget("rvcToolA"_id, [] { return LocalPath{}; }),
        customWidget("rvcToolB"_id, [] { return LocalPath{}; }),
        alphaHeadUI(),
        sliderF("rvcToolAlpha"_id),
        mergeSrHeadUI(),
        combo("rvcToolMergeSr"_id),
        mergeF0HeadUI(),
        combo("rvcToolMergeF0"_id),
        mergeVersionHeadUI(),
        combo("rvcToolMergeVersion"_id),
        label("rvcToolMergeInfoLabel"_id, "融合模型说明 info（写入产物；可空 = 沿用默认文案）"),
        inputTextString("rvcToolMergeInfo"_id),
        label("rvcToolMergeOutLabel"_id, "融合输出（.pth，可直接编辑路径）"),
        inputTextString("rvcToolMergeOut"_id),
        checkBox("rvcToolForce"_id));
}

inline auto extractToolBodyUI() {
    return column("rvcExtractToolBody"_id).children(
        customWidget("rvcToolExtractModel"_id, [] { return LocalPath{}; }),
        extractSrHeadUI(),
        combo("rvcToolSr"_id),
        extractF0HeadUI(),
        combo("rvcToolF0"_id),
        extractVersionHeadUI(),
        combo("rvcToolVersion"_id),
        label("rvcToolExtractInfoLabel"_id, "提取模型说明 info（空 = 官方默认文案）"),
        inputTextString("rvcToolExtractInfo"_id),
        checkBox("rvcToolExtractNoHalf"_id),
        label("rvcToolExtractOutLabel"_id, "提取输出（.pth，可直接编辑路径）"),
        inputTextString("rvcToolExtractOut"_id));
}

inline auto infoToolBodyUI() {
    return column("rvcInfoToolBody"_id).children(
        inputTextString("rvcToolInfo"_id),
        inputTextString("rvcToolInfoOut"_id),
        toolInfoActionsUI());
}

inline auto mergeToolGroupUI() {
    return collapsing("rvcMergeGroup"_id, mergeToolBodyUI());
}

inline auto extractToolGroupUI() {
    return collapsing("rvcExtractGroup"_id, extractToolBodyUI());
}

inline auto infoToolGroupUI() {
    return collapsing("rvcInfoGroup"_id, infoToolBodyUI());
}

inline auto toolColUI() {
    return column("rvcToolCol"_id).children(
        customWidget("rvcToolTitle"_id, [] { return SectionTitle{}; }),
        mergeToolGroupUI(),
        extractToolGroupUI(),
        infoToolGroupUI(),
        label("rvcToolHint"_id, ""),
        spacer("rvcToolFill"_id));
}

inline auto toolTabUI() {
    return column("rvcToolTabWrap"_id).children(scroll("rvcToolScroll"_id, toolColUI()));
}

inline auto separationActionsUI() {
    return row("rvcSepActions"_id).children(
        button("rvcSepStart"_id, "开始分离"),
        button("rvcSepOpen"_id, "输出目录"),
        button("rvcSepStop"_id, "停止分离"));
}

inline auto separationColUI() {
    return column("rvcSepCol"_id).children(
        customWidget("rvcSepTitle"_id, [] { return SectionTitle{}; }),
        customWidget("rvcSepInput"_id, [] { return SeparationInput{}; }),
        button("rvcSepInputDir"_id, "选择输入目录"),
        row("rvcSepPresetRow"_id).children(
            label("caption"_id, ""),
            widget<SeparationPreset>()),
        label("rvcSepModelInfo"_id, ""),
        customWidget("rvcSepModels"_id, [] { return SeparationModels{}; }),
        customWidget("rvcSepWeights"_id, [] { return LocalPath{}; }),
        customWidget("rvcSepYaml"_id, [] { return LocalPath{}; }),
        customWidget("rvcSepPrimary"_id, [] { return LocalPath{}; }),
        customWidget("rvcSepSecondary"_id, [] { return LocalPath{}; }),
        row("rvcSepDeviceRow"_id).children(
            label("caption"_id, ""),
            combo("rvcSepDevice"_id)),
        row("rvcSepFormatRow"_id).children(
            label("caption"_id, ""),
            combo("rvcSepFormat"_id)),
        sliderInt("rvcSepBitrate"_id));
}

inline auto separationTabUI() {
    return column("rvcSepWrap"_id).children(scroll("rvcSepScroll"_id, separationColUI()));
}

inline auto faqTabUI() {
    return column("rvcFaqWrap"_id).children(
        scroll("rvcFaqScroll"_id, textWrapped("rvcFaqText"_id)));
}

inline auto doneRowUI() {
    return row("rvcDoneRow"_id).children(button("rvcPlay"_id, "试听结果"), button("rvcOpenDir"_id, "打开输出目录"));
}

inline auto conversionUI() {
    return column("convert"_id).margin(0).children(convertTabUI(), doneRowUI(), actionsUI());
}
inline auto toolsUI() {
    return column("tools"_id).margin(0).children(toolTabUI(), toolActionsUI());
}
inline auto separationUI() {
    return column("separation"_id).margin(0).children(separationTabUI(), separationActionsUI());
}

} // namespace rvc_ui

struct ConversionPanel {
    ConversionPanel(WorkspaceSettings& prefs, OutputHistory& history, DialogService& dialogs)
        : conversion(std::make_unique<RvcConversion>(prefs, history)), files(dialogs) {}
    std::unique_ptr<RvcConversion> conversion;
    DialogService& files;
    Mk::EventSubscription ready;
    mk::Motion progress;
    Mk::View<ConversionPanel> ui;
    auto layout() { return rvc_ui::conversionUI(); }
    void init();
    void load_defaults();
    void refresh(float fs);
    auto& form();
    ConversionInput& input();
    void switch_conversion_mode(bool batch);
};

struct ModelToolsPanel {
    WorkspaceSettings& settings;
    DialogService& files;
    std::unique_ptr<RvcModelToolController> controller;
    ModelToolsPanel(WorkspaceSettings& prefs, DialogService& dialogs)
        : settings(prefs), files(dialogs),
          controller(std::make_unique<RvcModelToolController>(prefs.log, prefs.feedback)) {}
    ModelToolsPanel(ModelToolsPanel&&) = default;
    mk::Motion progress;
    struct ExtractLogOptions { int sample_rate_index, f0_index, version_index; };
    using Hints = tasks::Latest<std::optional<ExtractLogOptions>>;
    std::unique_ptr<Hints> hints = std::make_unique<Hints>();
    bool reading = false;
	float tool_alpha_ = 0.5f;
	bool tool_force_ = false;
	int tool_sr_index_ = 0;        // 0=自动, 1=32k, 2=40k, 3=48k
	int tool_f0_index_ = 0;        // 0=自动, 1=f0=0, 2=f0=1
	int tool_version_index_ = 0;   // 0=自动, 1=v1, 2=v2
	// merge 的 sr/f0/version/info（官方 process_ckpt merge 的完整参数；C++ CLI 同名）
	int tool_merge_sr_index_ = 0;
	int tool_merge_f0_index_ = 0;
	int tool_merge_version_index_ = 0;

	bool tool_extract_no_half_ = false;

    Mk::View<ModelToolsPanel> ui;
    auto layout() { return rvc_ui::toolsUI(); }
    void init();
    void refresh(float fs);
    auto& form();
    auto& merge_form();
    auto& extract_form();
    auto& info_form();
    ~ModelToolsPanel() { if (controller && controller->rvc_tool.active()) controller->cancel_rvc_model_tool(); }
};

struct SeparationPanel {
    WorkspaceSettings& settings;
    DialogService& files;
    std::unique_ptr<SeparationJob> job = std::make_unique<SeparationJob>();
    int separation_device_ = 0, separation_format_ = 1, separation_bitrate_ = 320;
    Mk::View<SeparationPanel> ui;
    auto layout() { return rvc_ui::separationUI(); }
    void init();
    void refresh(float fs);
    void start();
};

struct RvcFaq {
    WorkspaceSettings& settings;
    std::unique_ptr<tasks::Latest<std::string>> read = std::make_unique<tasks::Latest<std::string>>();
    std::optional<std::string> directory;
    Mk::View<RvcFaq> ui;
    auto layout() { return rvc_ui::faqTabUI(); }
    static std::string faq_text(const std::string& root);
    void refresh();
};

inline auto& ConversionPanel::form() { return ui.find("rvcConvertCol"_id); }
inline ConversionInput& ConversionPanel::input() { return form()["rvcInput"_id]; }
inline auto& ModelToolsPanel::form() { return ui.find("rvcToolCol"_id); }
inline auto& ModelToolsPanel::merge_form() { return ui.find("rvcMergeToolBody"_id); }
inline auto& ModelToolsPanel::extract_form() { return ui.find("rvcExtractToolBody"_id); }
inline auto& ModelToolsPanel::info_form() { return ui.find("rvcInfoToolBody"_id); }

struct RvcPage {
    static constexpr int destination = screen::Conversion;
    WorkspaceSettings& prefs;
    OutputHistory& history;
    DialogService& files;
    int tab_index = 0;
    Mk::View<RvcPage> ui;
    auto layout() {
        using namespace Mk::ui;
        return row("rvcRoot"_id).margin(0).children(Mk::ui::card("rvcParamsCard"_id).child(
            column("rvcParamsBody"_id).margin(0).children(
                component("rvcTabConvert"_id, ConversionPanel{prefs, history, files}),
                component("rvcTabTools"_id, ModelToolsPanel{prefs, files}),
                component("rvcTabSep"_id, SeparationPanel{prefs, files}),
                component("rvcTabFaq"_id, RvcFaq{prefs}))));
    }
    void init();
    void refresh();
    PageStatus status();
    Monitor monitor() const;
    ConversionInput& input() const { return ui.find("rvcTabConvert"_id).input(); }
    RvcConversion& conversion() const { return *ui.find("rvcTabConvert"_id).conversion; }
    RvcModelToolController& tools() const { return *ui.find("rvcTabTools"_id).controller; }
    void notify(const auto& signal);
    void poll(bool completed) {
        if (completed || conversion().rvc.running) conversion().poll_rvc();
        if (tools().rvc_tool.active()) tools().poll_rvc_model_tool();
    }
};

inline void RvcPage::notify(const auto& signal) {
    conversion().notify(signal);
    tools().runner.set_completion_signal(signal);
    auto& form = ui.find("rvcTabConvert"_id).form();
    form["rvcSpeaker"_id].read.set_completion_signal(signal);
    form["rvcModelMenu"_id]["rvcModelPreset"_id].scan.set_completion_signal(signal);
    ui.find("rvcTabFaq"_id).read->set_completion_signal(signal);
    ui.find("rvcTabTools"_id).hints->set_completion_signal(signal);
    ui.find("rvcTabSep"_id).ui.find("rvcSepModels"_id).scan.set_completion_signal(signal);
}
} // namespace voc::ui
}

extern "C++" {
namespace voc::ui::rvc_page {
inline constexpr const char* kInputFilters = "音频 (*.wav;*.wave;*.flac;*.mp3;*.m4a;*.aac;*.wma;*.mp4)";
inline constexpr const char* kInputPatterns = "*.wav;*.wave;*.flac;*.mp3;*.m4a;*.aac;*.wma;*.mp4";

}
}
