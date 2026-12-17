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

inline auto ganRowUI() {
    return row("trainGanRow"_id).children(
        label("trainGanLabel"_id, "判别器 GAN 微调（MPD/MSD）"),
        spacer("trainGanGrow"_id),
        button("trainGanToggle"_id, ""));
}

inline auto indexRowUI() {
    return row("trainIndexRow"_id).children(
        label("trainIndexLabel"_id, "训练后构建 faiss index"),
        spacer("trainIndexGrow"_id),
        button("trainIndexToggle"_id, ""));
}

inline auto hfRowUI() {
    return row("trainHfRow"_id).children(
        label("trainHfLabel"_id, "高频保持（冻结底模蒸馏）"),
        spacer("trainHfGrow"_id),
        button("trainHfToggle"_id, ""));
}

inline auto slicerRowUI() {
    return row("trainSlicerRow"_id).children(
        label("trainSlicerLabel"_id, "官方 Slicer2 + 每切片归一化"),
        spacer("trainSlicerGrow"_id),
        button("trainSlicerToggle"_id, ""));
}

inline auto resumeRowUI() {
    return row("trainResumeRow"_id).children(
        label("trainResumeLabel"_id, "断点续训（中断后自动从最近 epoch 继续）"),
        spacer("trainResumeGrow"_id),
        button("trainResumeToggle"_id, ""));
}

inline auto gradClipRowUI() {
    return row("trainGradClipRow"_id).children(
        label("trainGradClipLabel"_id, "梯度裁剪（官方口径：默认关，只统计 norm）"),
        spacer("trainGradClipGrow"_id),
        button("trainGradClipToggle"_id, ""));
}

inline auto ampRowUI() {
    return row("trainAmpRow"_id).children(
        label("trainAmpLabel"_id, "AMP（CUDA fp16 自动混合精度）"),
        spacer("trainAmpGrow"_id),
        widget<Choice<"trainAmpMode">>());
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

inline auto cacheRowUI() {
    return row("trainCacheRow"_id).children(
        label("trainCacheLabel"_id, "GPU 数据缓存（数据集常驻显存，提速）"),
        spacer("trainCacheGrow"_id),
        button("trainCacheToggle"_id, ""));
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
        customWidget("trainParamsTitle"_id, [] { return SectionTitle{}; }),
        field_ui::pathUI("trainMedia"_id),
        mediaDirRowUI(),
        datasetModeHeadUI(),
        widget<Choice<"trainDatasetMode">>(),
        sliderInt("trainSingleSpeakerId"_id),
        field_ui::pathUI("trainDataset"_id),
        component("trainSpeakerEditor"_id, SpeakerEditor{}).connect(files),
        field_ui::pathUI("trainOutput"_id),
        field_ui::pathUI("trainBase"_id),
        field_ui::pathUI("trainDiscriminatorBase"_id),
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
        ganRowUI(),
        indexRowUI(),
        hfRowUI(),
        slicerRowUI(),
        resumeRowUI(),
        gradClipRowUI(),
        ampRowUI(),
        ampInitHeadUI(),
        sliderF("trainAmpInitScale"_id),
        cacheRowUI(),
        cacheBudgetRowUI(),
        deviceHeadUI(),
        widget<Choice<"trainDevice">>(),
        textWrapped("trainDeviceInfo"_id),
        label("trainF0MethodLabel"_id, "训练音高提取"),
        widget<Choice<"trainF0Method">>(),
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
    int stage_index = 0;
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
    mk::Motion progress_;
    DialogService& files_;
};

inline void TrainPage::notify(const auto& signal) {
    service_->notify(signal);
    ui.find("trainSpeakerEditor"_id).manifest->notify(signal);
}

} // namespace voc::ui

}
