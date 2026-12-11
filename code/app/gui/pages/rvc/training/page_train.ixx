export module voc.gui.pages.rvc.training.page_train;
import std;
import mkui;
import voc.gui.desktop_state;
export import voc.gui.components;
export import voc.gui.shared_page_layout_templates.form_with_results;
export import voc.workflows.conversion.speaker_manifest;

export extern "C++" {

// RVC 训练页（mkui/wg2 控件树）
//
// 结构：根 HBox = 左卡（素材 / 数据集目录 / 输出目录 / 训练参数 / 操作）
//                  + 右卡（阶段 + 进度 + 指标 + 日志）。
// 后端：voc 内纯 C++/LibTorch 训练链（rvc_train）：
//   素材解码（Media Foundation）→ 数据集特征（HuBERT/RMVPE/mel）→ 微调 net_g → 导出 savee .pth。
// 训练产物可直接在「变声」页加载。

namespace voc::ui {

struct TrainPage {
	static constexpr auto id = mk::Id("trainPage");

	DesktopApp* app = nullptr;
	int device_index = 0;
	int applied_device_index_ = -1;
	int applied_f0_method_ = 0;
	int dataset_mode_index = 0;
	int applied_dataset_mode_index_ = -1;
	int amp_mode_index = 0;              // AMP：0=自动（官方规则）/ 1=强制开 / 2=强制关
	int applied_amp_mode_index_ = -1;
	int stage_index = 0;

	std::vector<SpeakerRowDraft> speaker_rows_ = std::vector<SpeakerRowDraft>(2);
	std::size_t speaker_row_ = 0;
	std::string speaker_source_;
	std::string speaker_status_;
	SpeakerManifestJob speaker_manifest_;

	using EpochHead = mk::HBox<mk::Id("trainEpochHead"),
		mk::Label<mk::Id("trainEpochLabel")>,
		mk::Spacer<mk::Id("trainEpochGrow")>,
		mk::Label<mk::Id("trainEpochValue")>>;
	using BatchHead = mk::HBox<mk::Id("trainBatchHead"),
		mk::Label<mk::Id("trainBatchLabel")>,
		mk::Spacer<mk::Id("trainBatchGrow")>,
		mk::Label<mk::Id("trainBatchValue")>>;
	using LrHead = mk::HBox<mk::Id("trainLrHead"),
		mk::Label<mk::Id("trainLrLabel")>,
		mk::Spacer<mk::Id("trainLrGrow")>,
		mk::Label<mk::Id("trainLrValue")>>;
	using MinutesHead = mk::HBox<mk::Id("trainMinutesHead"),
		mk::Label<mk::Id("trainMinutesLabel")>,
		mk::Spacer<mk::Id("trainMinutesGrow")>,
		mk::Label<mk::Id("trainMinutesValue")>>;
	using SegmentsHead = mk::HBox<mk::Id("trainSegmentsHead"),
		mk::Label<mk::Id("trainSegmentsLabel")>,
		mk::Spacer<mk::Id("trainSegmentsGrow")>,
		mk::Label<mk::Id("trainSegmentsValue")>>;
	using GanRow = mk::HBox<mk::Id("trainGanRow"),
		mk::Label<mk::Id("trainGanLabel")>,
		mk::Spacer<mk::Id("trainGanGrow")>,
		mk::Button<mk::Id("trainGanToggle")>>;
	using IndexRow = mk::HBox<mk::Id("trainIndexRow"),
		mk::Label<mk::Id("trainIndexLabel")>,
		mk::Spacer<mk::Id("trainIndexGrow")>,
		mk::Button<mk::Id("trainIndexToggle")>>;
	using HfRow = mk::HBox<mk::Id("trainHfRow"),
		mk::Label<mk::Id("trainHfLabel")>,
		mk::Spacer<mk::Id("trainHfGrow")>,
		mk::Button<mk::Id("trainHfToggle")>>;
	using SlicerRow = mk::HBox<mk::Id("trainSlicerRow"),
		mk::Label<mk::Id("trainSlicerLabel")>,
		mk::Spacer<mk::Id("trainSlicerGrow")>,
		mk::Button<mk::Id("trainSlicerToggle")>>;
	using ResumeRow = mk::HBox<mk::Id("trainResumeRow"),
		mk::Label<mk::Id("trainResumeLabel")>,
		mk::Spacer<mk::Id("trainResumeGrow")>,
		mk::Button<mk::Id("trainResumeToggle")>>;
	using GradClipRow = mk::HBox<mk::Id("trainGradClipRow"),
		mk::Label<mk::Id("trainGradClipLabel")>,
		mk::Spacer<mk::Id("trainGradClipGrow")>,
		mk::Button<mk::Id("trainGradClipToggle")>>;
	// P1-8 训练性能（task-27）：AMP / GPU 数据缓存 + 预算；仅 CUDA 训练可用
	using AmpRow = mk::HBox<mk::Id("trainAmpRow"),
		mk::Label<mk::Id("trainAmpLabel")>,
		mk::Spacer<mk::Id("trainAmpGrow")>,
		mk::Combo<mk::Id("trainAmpMode")>>;
	// save_every_epoch（官方 webui.py:2389-2396 滑条 1..50）
	using SaveEveryHead = mk::HBox<mk::Id("trainSaveEveryHead"),
		mk::Label<mk::Id("trainSaveEveryLabel")>,
		mk::Spacer<mk::Id("trainSaveEveryGrow")>,
		mk::Label<mk::Id("trainSaveEveryValue")>>;
	// 训练集类型（官方 webui.py:2262-2266 单说话人目录 / 多说话人根）
	using DatasetModeHead = mk::HBox<mk::Id("trainDatasetModeHead"),
		mk::Label<mk::Id("trainDatasetModeLabel")>,
		mk::Spacer<mk::Id("trainDatasetModeGrow")>>;
	using SpeakerPathRow = mk::HBox<mk::Id("trainSpeakerPathRow"),
		mk::InputTextString<mk::Id("trainSpeakerPath")>,
		mk::Button<mk::Id("trainSpeakerBrowse")>>;
	using SpeakerNav = mk::HBox<mk::Id("trainSpeakerNav"),
		mk::Button<mk::Id("trainSpeakerPrev")>,
		mk::Button<mk::Id("trainSpeakerNext")>,
		mk::Button<mk::Id("trainSpeakerAdd")>,
		mk::Button<mk::Id("trainSpeakerRemove")>>;
	using SpeakerEditor = mk::VBox<mk::Id("trainSpeakerEditor"),
		mk::Label<mk::Id("trainSpeakerPosition")>,
		SpeakerPathRow,
		mk::InputTextString<mk::Id("trainSpeakerName")>,
		mk::InputTextString<mk::Id("trainSpeakerId")>,
		mk::InputTextString<mk::Id("trainSpeakerRepeat")>,
		SpeakerNav,
		mk::Button<mk::Id("trainSpeakerSave")>,
		mk::TextWrapped<mk::Id("trainSpeakerStatus")>>;
	// AMP 初始 GradScaler scale（官方 65536；仅 CUDA AMP 生效）
	using AmpInitHead = mk::HBox<mk::Id("trainAmpInitHead"),
		mk::Label<mk::Id("trainAmpInitLabel")>,
		mk::Spacer<mk::Id("trainAmpInitGrow")>,
		mk::Label<mk::Id("trainAmpInitValue")>>;
	using CacheRow = mk::HBox<mk::Id("trainCacheRow"),
		mk::Label<mk::Id("trainCacheLabel")>,
		mk::Spacer<mk::Id("trainCacheGrow")>,
		mk::Button<mk::Id("trainCacheToggle")>>;
	using CacheBudgetRow = mk::HBox<mk::Id("trainCacheBudgetRow"),
		mk::Label<mk::Id("trainCacheBudgetLabel")>,
		mk::SliderInt<mk::Id("trainCacheMaxMb")>>;
	using MediaDirRow = mk::HBox<mk::Id("trainMediaDirRow"),
		mk::Label<mk::Id("trainMediaDirLabel")>,
		mk::Spacer<mk::Id("trainMediaDirGrow")>,
		mk::Button<mk::Id("trainMediaDirPick")>>;
	using DeviceHead = mk::HBox<mk::Id("trainDeviceHead"),
		mk::Label<mk::Id("trainDeviceLabel")>,
		mk::Spacer<mk::Id("trainDeviceGrow")>>;

	using Actions = mk::HBox<mk::Id("trainActions"),
		mk::Button<mk::Id("trainRun")>,
		mk::Button<mk::Id("trainCancel")>,
		mk::Button<mk::Id("trainOpenOut")>,
		mk::Button<mk::Id("trainOpenLogs")>,
		mk::Button<mk::Id("trainUseModel")>>;

	using ParamsCol = mk::VBox<mk::Id("trainParamsCol"),
		SectionTitle<mk::Id("trainParamsTitle")>,
		PathRow<mk::Id("trainMedia")>,
		MediaDirRow,
		DatasetModeHead,
		mk::Combo<mk::Id("trainDatasetMode")>,
		mk::SliderInt<mk::Id("trainSingleSpeakerId")>,
		PathRow<mk::Id("trainDataset")>,
		SpeakerEditor,
		PathRow<mk::Id("trainOutput")>,
		PathRow<mk::Id("trainBase")>,
		PathRow<mk::Id("trainDiscriminatorBase")>,
		mk::Label<mk::Id("trainBaseInfo")>,
		EpochHead,
		mk::SliderInt<mk::Id("trainEpochs")>,
		BatchHead,
		mk::SliderInt<mk::Id("trainBatch")>,
		SaveEveryHead,
		mk::SliderInt<mk::Id("trainSaveEvery")>,
		mk::CheckBox<mk::Id("trainSaveLatest")>,
		mk::CheckBox<mk::Id("trainSaveWeights")>,
		LrHead,
		mk::SliderF<mk::Id("trainLr")>,
		MinutesHead,
		mk::SliderInt<mk::Id("trainMinutes")>,
		SegmentsHead,
		mk::SliderInt<mk::Id("trainSegments")>,
		GanRow,
		IndexRow,
		HfRow,
		SlicerRow,
		ResumeRow,
		GradClipRow,
		AmpRow,
		AmpInitHead,
		mk::SliderF<mk::Id("trainAmpInitScale")>,
		CacheRow,
		CacheBudgetRow,
		DeviceHead,
		mk::Combo<mk::Id("trainDevice")>,
		mk::TextWrapped<mk::Id("trainDeviceInfo")>,
		mk::Label<mk::Id("trainF0MethodLabel")>,
		mk::Combo<mk::Id("trainF0Method")>,
		mk::Label<mk::Id("trainShardLabel")>,
		mk::InputTextString<mk::Id("trainFeatureDevices")>,
		mk::InputTextString<mk::Id("trainPitchDevices")>,
		mk::Label<mk::Id("trainHint")>,
		mk::Combo<mk::Id("trainStage")>,
		mk::Spacer<mk::Id("trainFill")>>;

	// 参数卡内容超出时页内滚动（新增训练工作流/AMP 参数后行数变多，避免压缩重叠）
	using ParamsBody = FormWithResults<mk::Id("trainParamsBody"), mk::Id("trainParamsScroll"), ParamsCol, Actions>;

	using Root = mk::HBox<mk::Id("trainRoot"),
		mk::Card<mk::Id("trainParamsCard"), ParamsBody>>;

	Root root;
	Mk::wg2::ChromeSlot chromeSlot{};

	explicit TrainPage(DesktopApp& a);
	void draw(const Rect& r);

private:
	void draw_speaker_editor(SpeakerEditor& editor, float fs);
	void save_speaker_rows();
};

} // namespace voc::ui

}
