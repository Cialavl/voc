export module voc.gui.pages.rvc.training.page_train;
import std;
export import voc.workflows.conversion;
import mkui;
export import voc.gui.components;
export import voc.workflows.conversion.speaker_manifest;

export extern "C++" {

// RVC 训练页（mkui/wg2 控件树）
//
// 结构：根 HBox = 左卡（素材 / 数据集目录 / 输出目录 / 训练参数 / 操作）
//                  + 右卡（阶段 + 进度 + 指标 + 日志）。
// 后端：voc 内纯 C++/LibTorch 训练链（rvc_train）：
//   素材解码 → 数据集特征（HuBERT/RMVPE/mel）→ 微调 net_g → 导出 savee .pth。
// 训练产物可直接在「变声」页加载。

namespace voc::ui {

namespace train_ui {
using namespace Mk::ui;
using Mk::ui::button;
using Mk::ui::card;

inline auto epochHeadUI() {
    return row("trainEpochHead"_id).children(
        label("trainEpochLabel"_id, "训练轮数（epoch）"),
        spacer("trainEpochGrow"_id),
        label("trainEpochValue"_id, ""));
}

inline auto batchHeadUI() {
    return row("trainBatchHead"_id).children(
        label("trainBatchLabel"_id, "batch size"),
        spacer("trainBatchGrow"_id),
        label("trainBatchValue"_id, ""));
}

inline auto lrHeadUI() {
    return row("trainLrHead"_id).children(
        label("trainLrLabel"_id, "学习率"),
        spacer("trainLrGrow"_id),
        label("trainLrValue"_id, ""));
}

inline auto minutesHeadUI() {
    return row("trainMinutesHead"_id).children(
        label("trainMinutesLabel"_id, "数据集时长上限（分钟，0=全量）"),
        spacer("trainMinutesGrow"_id),
        label("trainMinutesValue"_id, ""));
}

inline auto segmentsHeadUI() {
    return row("trainSegmentsHead"_id).children(
        label("trainSegmentsLabel"_id, "最多训练段数（0=全部）"),
        spacer("trainSegmentsGrow"_id),
        label("trainSegmentsValue"_id, ""));
}

inline auto ampRowUI() {
    return row("trainAmpRow"_id).children(
        label("trainAmpLabel"_id, "AMP（CUDA fp16 自动混合精度）"),
        spacer("trainAmpGrow"_id),
        combo("trainAmpMode"_id));
}

inline auto saveEveryHeadUI() {
    return row("trainSaveEveryHead"_id).children(
        label("trainSaveEveryLabel"_id, "保存频率 save_every_epoch（每 N 轮存检查点）"),
        spacer("trainSaveEveryGrow"_id),
        label("trainSaveEveryValue"_id, ""));
}

inline auto datasetModeHeadUI() {
    return row("trainDatasetModeHead"_id).children(
        label("trainDatasetModeLabel"_id, "训练集类型"),
        spacer("trainDatasetModeGrow"_id));
}

inline auto speakerPathRowUI() {
    return row("trainSpeakerPathRow"_id).children(
        inputTextString("trainSpeakerPath"_id),
        button("trainSpeakerBrowse"_id, "选择目录"));
}

inline auto speakerNavUI() {
    return row("trainSpeakerNav"_id).children(
        button("trainSpeakerPrev"_id, "上一行"),
        button("trainSpeakerNext"_id, "下一行"),
        button("trainSpeakerAdd"_id, "新增行"),
        button("trainSpeakerRemove"_id, "删除当前行"));
}

inline auto speakerEditorUI() {
    return column("trainSpeakerFields"_id).children(
        label("trainSpeakerPosition"_id, ""),
        speakerPathRowUI(),
        inputTextString("trainSpeakerName"_id),
        inputTextString("trainSpeakerId"_id),
        inputTextString("trainSpeakerRepeat"_id),
        speakerNavUI(),
        button("trainSpeakerSave"_id, "保存训练集清单"),
        textWrapped("trainSpeakerStatus"_id));
}

inline auto ampInitHeadUI() {
    return row("trainAmpInitHead"_id).children(
        label("trainAmpInitLabel"_id, "AMP 初始缩放 amp_init_scale（默认 65536）"),
        spacer("trainAmpInitGrow"_id),
        label("trainAmpInitValue"_id, ""));
}

inline auto cacheBudgetRowUI() {
    return row("trainCacheBudgetRow"_id).children(
        label("trainCacheBudgetLabel"_id, "GPU 数据缓存预算（MB，0=不限）"),
        sliderInt("trainCacheMaxMb"_id));
}

inline auto mediaDirRowUI() {
    return row("trainMediaDirRow"_id).children(
        label("trainMediaDirLabel"_id, ""),
        spacer("trainMediaDirGrow"_id),
        button("trainMediaDirPick"_id, "选择目录"));
}

inline auto deviceHeadUI() {
    return row("trainDeviceHead"_id).children(
        label("trainDeviceLabel"_id, "训练设备"),
        spacer("trainDeviceGrow"_id));
}

inline auto actionsUI() {
    return row("trainActions"_id).children(
        button("trainRun"_id, "开始训练"),
        button("trainCancel"_id, "取消"),
        button("trainOpenOut"_id, "输出目录"),
        button("trainOpenLogs"_id, "训练日志"),
        button("trainUseModel"_id, "用此模型"));
}

struct SpeakerEditor {
    Mk::View<SpeakerEditor> ui;
    auto layout() { return speakerEditorUI(); }
    std::unique_ptr<SpeakerManifestJob> manifest = std::make_unique<SpeakerManifestJob>();
	std::vector<SpeakerRowDraft> speaker_rows_ = std::vector<SpeakerRowDraft>(2);
	std::size_t speaker_row_ = 0;
	std::string speaker_source_;
    void select_row(std::size_t index);

    void connect(DialogService& files);
    void refresh(float fs, RvcTraining& training, DialogService& files);
    void save();
};

inline auto paramsColUI(DialogService& files) {
    return column("trainParamsCol"_id).children(
        field_ui::headingUI("trainParamsTitle"_id),
        field_ui::browseUI("trainMedia"_id),
        mediaDirRowUI(),
        datasetModeHeadUI(),
        combo("trainDatasetMode"_id),
        sliderInt("trainSingleSpeakerId"_id),
        field_ui::browseUI("trainDataset"_id),
        component("trainSpeakerEditor"_id, SpeakerEditor{}).connect(files),
        field_ui::browseUI("trainOutput"_id),
        field_ui::pathUI("trainBase"_id, button("reset"_id, "用默认"), button("browse"_id, "浏览")),
        field_ui::pathUI("trainDiscriminatorBase"_id, button("reset"_id, "用默认"), button("browse"_id, "浏览")),
        label("trainBaseInfo"_id, ""),
        epochHeadUI(),
        sliderInt("trainEpochs"_id),
        batchHeadUI(),
        sliderInt("trainBatch"_id),
        saveEveryHeadUI(),
        sliderInt("trainSaveEvery"_id),
        checkBox("trainSaveLatest"_id),
        checkBox("trainSaveWeights"_id),
        lrHeadUI(),
        sliderF("trainLr"_id),
        minutesHeadUI(),
        sliderInt("trainMinutes"_id),
        segmentsHeadUI(),
        sliderInt("trainSegments"_id),
        checkBox("trainGan"_id),
        checkBox("trainIndex"_id),
        checkBox("trainHf"_id),
        checkBox("trainSlicer"_id),
        checkBox("trainResume"_id),
        checkBox("trainGradClip"_id),
        ampRowUI(),
        ampInitHeadUI(),
        sliderF("trainAmpInitScale"_id),
        checkBox("trainCache"_id),
        cacheBudgetRowUI(),
        deviceHeadUI(),
        combo("trainDevice"_id),
        textWrapped("trainDeviceInfo"_id),
        label("trainF0MethodLabel"_id, "训练音高提取"),
        combo("trainF0Method"_id),
        label("trainShardLabel"_id, "特征提取设备（按顺序分片）"),
        inputTextString("trainFeatureDevices"_id),
        inputTextString("trainPitchDevices"_id),
        label("trainHint"_id, ""),
        combo("trainStage"_id),
        spacer("trainFill"_id));
}

inline auto paramsBodyUI(DialogService& files) {
    return column("trainParamsBody"_id).children(scroll("trainParamsScroll"_id, paramsColUI(files)), actionsUI());
}

inline auto layout(DialogService& files) {
    return row("trainRoot"_id).children(card("trainParamsCard"_id).child(paramsBodyUI(files)));
}

} // namespace train_ui

struct TrainPage {
    static constexpr int destination = screen::Training;
    PageStatus status();
    Monitor monitor() const;


	std::function<void()> onConversion;
    Mk::View<TrainPage> ui;
    auto layout() { return train_ui::layout(files_); }
    explicit TrainPage(DialogService& files) : files_(files) {}
    void connect(WorkspaceSettings& prefs);
    void refresh();
    void notify(const auto& signal);
    void poll(bool completed) {
        if (completed || service_->rvc_train.running) service_->poll_rvc_train();
    }
    RvcTraining& service() { return *service_; }

private:
    std::unique_ptr<RvcTraining> service_;
    Mk::EventSubscription ready_;
    mk::Motion progress_;
    DialogService& files_;
};

inline void TrainPage::notify(const auto& signal) {
    service_->notify(signal);
    ui.find("trainSpeakerEditor"_id).manifest->notify(signal);
}

} // namespace voc::ui

}
