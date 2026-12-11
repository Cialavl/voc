export module voc.gui.pages.longcat.workshop.slice_editor.page_slice_workbench;
import std;
import mkui;
import voc.gui.desktop_state;
import voc.models.audio_batch;
export import voc.audio.playback.preview;
export import voc.gui.components;
export import voc.tasks.tasks;
export import voc.workflows.workshop.project.slice_project;

export extern "C++" {

// 专业音频切片工作台（龙猫 · 语音切片页）。
//   - 输入 raw/<角色>/ 目录（每个角色：媒体文件 + 可选同名 txt）；
//   - 复用 vocsp 的 ASR/VAD/DP/CTC 切片引擎做分析，导入切点/文本；
//   - 可视化时间轴：波形 + 切点拖动 + 缩放/平移 + 选中/播放；
//   - 区间列表 ↔ 文本列表联动；异常切片文字/颜色提示；
//   - 导出龙猫切片 / GSV 训练清单 / 切点 JSON，并可加载切点 JSON。

namespace voc::ui {

struct SliceWorkbenchPage {
	static constexpr auto id = mk::Id("sliceWorkbenchPage");

	DesktopApp* app = nullptr;

	// —— 工程/分析状态 ——
	SliceProject project;
	std::string raw_dir;
	std::string output_dir;
	std::vector<std::string> characters;
	std::vector<const char*> character_items;
	int character_index = 0;
	std::string character;
	bool was_analyzing = false;
	std::string last_error;
	std::string scanned_raw;
	bool autorun_started = false;
	bool force_asr = false;
	bool use_uvr = false;
	bool use_denoise = false;
	std::string denoise_weight;
	std::string scanned_uvr_dir;
	std::vector<std::string> uvr_preset_names;
	std::vector<const char*> uvr_preset_ptrs;
	std::vector<std::filesystem::path> uvr_preset_paths;
	int uvr_preset_index = 0;
	int preprocess_device_index = 0;
	std::atomic<bool> preprocess_running{false};
	std::atomic<bool> preprocess_done{false};
	std::string preprocess_phase;
	std::string preprocess_error;
	std::string processed_media;
	std::string preprocess_text_path;
	std::string pipeline_raw_dir;
	std::mutex preprocess_mutex;
	std::atomic<bool> asr_running{false};
	std::atomic<bool> asr_done{false};
	std::string asr_phase;
	std::string asr_error;
	std::vector<SliceCut> asr_cuts;
	std::vector<SliceCut> draft_cuts;   // 流式展示的草稿区间（最终仍由 import_result 覆盖）
	std::filesystem::file_time_type analysis_mtime_cutoff{};   // 本次分析开始时间，过滤旧切片
	std::string last_analysis_summary;   // 最近一次分析/导入的完成摘要，状态栏持久显示
	int draft_done = 0;
	int draft_total = 0;
	int draft_stage = 0;
	std::mutex asr_mutex;
	bool json_loaded = false;
	bool export_test_done = false;
	bool import_test_done = false;
	bool voice_test_done = false;

	// 异步载入音频 + 峰值/频谱（避免点「分析」时 UI 线程解码卡死）
	std::atomic<bool> audio_loading{false};
	std::atomic<bool> audio_ready{false};
	std::atomic<bool> audio_failed{false};
	std::string audio_path_pending;
	std::string audio_error;
	int audio_pending_action = 0;   // 1 = 载入完成后启动 ASR
	std::string audio_next_path;     // 载入中再次换目录时排队，避免 UI 线程同步解码/join
	int audio_next_action = 0;
	bool audio_next_reset_project = false;
	std::shared_ptr<const SliceSamples> loaded_pcm;
	SliceAudioInfo loaded_info;
	std::vector<float> loaded_peaks;
	std::vector<float> loaded_spectrum;
	int loaded_spectrum_columns = 0;
	int loaded_spectrum_bands = 12;
	std::mutex audio_mutex;
	std::vector<float> peak_values;
	std::vector<float> spectrum;   // columns × bands 的归一化对数幅度
	int spectrum_columns = 0;
	int spectrum_bands = 12;

	// 时间轴视图
	double view_start = 0.0;
	double view_span = 0.0;
	int selected = -1;
	int dragging_cut = -1;   // 正在拖的切点下标
	bool dragging_start = true;
	double playhead = 0.0;
	bool playing = false;
	bool timeline_panning = false;
	bool timeline_sb_drag = false;
	float timeline_pan_x = 0.0f;
	int last_interval_selected = -2;
	double play_start = 0.0;
	double play_duration = 0.0;
	int speed_index = 2;     // 0.5 / 0.75 / 1 / 1.25 / 1.5 / 2
	struct SlicePreview {
        std::shared_ptr<audio::PreviewFile> file;
        double start{}, end{}, seconds{};
    };
    void leave_preview();
    tasks::Latest<SlicePreview> preview_job;
    std::shared_ptr<audio::PreviewFile> playing_file;
    bool preparing_preview = false;
    tasks::Latest<std::pair<bool, std::string>> export_job;
    bool exporting = false;
    tasks::Latest<SliceProject> import_job;
    bool importing = false;

	// 列表滚动
	float interval_scroll = 0.0f;
	float text_scroll = 0.0f;
	bool center_text_selection = false;

	// —— 控件树 ——
	using RoleRow = mk::HBox<mk::Id("swRoleRow"),
		mk::Label<mk::Id("swRoleLabel")>,
		mk::Combo<mk::Id("swRole")>,
		mk::CheckBox<mk::Id("swForceAsr")>,
		mk::Spacer<mk::Id("swRoleGrow")>,
		mk::Button<mk::Id("swAnalyze")>,
		mk::Button<mk::Id("swCancel")>>;

	using PreprocessRow = mk::HBox<mk::Id("swPreRow"),
		mk::Label<mk::Id("swPreLabel")>,
		mk::CheckBox<mk::Id("swUvr")>,
		mk::CheckBox<mk::Id("swDenoise")>,
		mk::Spacer<mk::Id("swPreGrow")>>;

	using PreprocessConfigRow = mk::HBox<mk::Id("swPreCfgRow"),
		mk::Label<mk::Id("swUvrPresetLabel")>,
		mk::Combo<mk::Id("swUvrPreset")>,
		mk::Label<mk::Id("swDeviceLabel")>,
		mk::Combo<mk::Id("swDevice")>,
		mk::Spacer<mk::Id("swPreCfgGrow")>>;

	using PlayRow = mk::HBox<mk::Id("swPlayRow"),
		mk::Button<mk::Id("swPlay")>,
		mk::Button<mk::Id("swStop")>,
		mk::Label<mk::Id("swSpeedLabel")>,
		mk::Combo<mk::Id("swSpeed")>,
		mk::Spacer<mk::Id("swPlayGrow")>,
		mk::Label<mk::Id("swTime")>>;

	using ListsRow = mk::HBox<mk::Id("swLists"),
		mk::ChildRegion<mk::Id("swIntervals")>,
		mk::ChildRegion<mk::Id("swTexts")>>;

	using Footer = mk::HBox<mk::Id("swFooter"),
		mk::Button<mk::Id("swExportLongcat")>,
		mk::Button<mk::Id("swExportGsv")>,
		mk::Button<mk::Id("swSaveJson")>,
		mk::Button<mk::Id("swLoadJson")>,
		mk::Spacer<mk::Id("swFooterGrow")>,
		mk::Button<mk::Id("swAddCut")>,
		mk::Button<mk::Id("swDeleteCut")>>;

	using Controls = mk::VBox<mk::Id("swControls"),
		SectionTitle<mk::Id("swTitle")>,
		PathRow<mk::Id("swRaw")>,
		PathRow<mk::Id("swOutput")>,
		RoleRow,
		PreprocessRow,
		PreprocessConfigRow,
		PathRow<mk::Id("swDenoiseWeight")>,
		PlayRow,
		mk::ChildRegion<mk::Id("swTimeline")>,
		ListsRow,
		Footer,
		mk::TextWrapped<mk::Id("swStatus")>>;

    struct Sheet {
        static constexpr auto id = mk::Id("swSheet");
        using Body = mk::Card<mk::Id("swCard"), Controls>;
        Body card;
        float minimum_height = 0.f;
        mk::ChromeSlot chromeSlot{};
        mk::Size hint(const mk::Size& available) const {
            return {available.w, std::max(available.h, minimum_height)};
        }
        mk::Policy policy() const { return {}; }
        void draw(const Rect& bounds) { mk::layout(card, bounds); }
    };

    using Root = mk::ScrollArea<mk::Id("swScroll"), Sheet>;
	Root root;
	Mk::wg2::ChromeSlot chromeSlot{};

	explicit SliceWorkbenchPage(DesktopApp& a);
	~SliceWorkbenchPage();
	void draw(const Rect& rect);

private:
	void rescan_characters();
	void start_analysis();
	void start_asr_analysis();
	void start_preprocess(const std::string& media, const std::string& text_path);
	void poll_preprocess();
	void refresh_uvr_presets();
	void poll_asr();
	void import_result();
	void load_role_audio();
    void import_cuts(const std::string& path);
	void clear_loaded_audio();
	void reset_loaded_audio_state();
	void begin_audio_load(const std::string& media_path, int pending_action = 0);
	void start_pending_audio_load();
	void poll_audio_load();
	void play_selected(double speed);
	void draw_timeline(const Rect& area);
	void draw_interval_list(const Rect& area);
	void draw_text_list(const Rect& area);
	void ensure_text_centered();
	void select_cut(int index, bool center_texts);

    // Destroy workers before the state receiving their completions.
    tasks::Lane asr_thread, preprocess_thread, audio_thread;
};

} // namespace voc::ui

}
