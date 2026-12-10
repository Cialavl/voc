#pragma once

#include "app/gui/components/pages.h"
#include "app/gui/shared_page_layout_templates/form_with_results.h"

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
