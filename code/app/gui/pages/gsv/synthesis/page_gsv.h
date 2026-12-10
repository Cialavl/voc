#pragma once
#include "lib/workflows/assets/models/gsv_weight_catalog.h"
#include "app/gui/pages/gsv/synthesis/page_layout.h"
// GPT-SoVITS v5 语音合成页（mkui/wg2 控件树）
//
// 结构：根 HBox = 左卡（模型/参考音/文本/采样参数/操作）
//                + 右卡（进度 / 阶段 / 结果 / 日志）。
// 引擎来自 gsv_cpp 的 gsv_engine（进程内静态库，后台线程 gsv::Runner）。
//
// 页面只负责：路径选择（文件对话框）、文本编辑、采样参数滑条、按钮事件、状态展示；
// 加载/参考音编码/生成的状态机在 App::start_gsv()/poll_gsv()（app.cpp）。
//
// 采样参数（与官方 WebUI/API 对齐）：
//   top_k / top_p / temperature / repetition_penalty / speed / fragment_interval / seed 直接可调；
//   sample_steps / cfg_rate 在 CFM 采样时生效，默认项映射到 Request 的 0 / NaN。
#include "app/gui/components/pages.h"
#include "app/gui/pages/gsv/data_tools/slicing/page_gsv_slice.h"
#include "app/gui/pages/gsv/data_tools/enhancement/page_gsv_enhance.h"
#include "app/gui/pages/gsv/data_tools/transcription/page_gsv_asr.h"
#include "app/gui/pages/gsv/data_tools/annotation/page_gsv_annotation.h"
#include "app/gui/pages/gsv/data_tools/dataset/page_gsv_prepare.h"
#include "app/gui/pages/gsv/training/page_gsv_training.h"

#include <cstdint>
#include <string>
#include <vector>

namespace voc::ui {

struct GsvPage {
	static constexpr auto id = mk::Id("gsvPage");

	App* app = nullptr;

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

	explicit GsvPage(App& a);
	void draw(const Rect& r);
	void rescan_weights(App& a);
    void poll_weights(App& a);
    std::string weight_preset_models_, weight_preset_training_base_;
    bool scanning_weights_ = false;
    tasks::Latest<std::vector<assets::WeightCandidate>> weight_scan_;
	void select_weight(App& a, int type, const std::string& picked);
};

} // namespace voc::ui
