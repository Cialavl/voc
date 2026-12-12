export module voc.gui.pages.longcat.workshop.slice_editor.page_slice_workbench;
import std;
import mkui;
import voc.gui.desktop_state;
import voc.foundation.file_identity;
import voc.models.audio_batch;
export import voc.audio.playback.preview;
export import voc.gui.components;
export import voc.tasks.tasks;
export import voc.workflows.workshop.project.slice_project;

export extern "C++" {

// 专业音频切片工作台（龙猫 · 语音切片页）。
//   - 输入 raw/<角色>/ 目录（每个角色：媒体文件 + 可选同名 txt）；
//   - 复用 vocsp 的 ASR/VAD/DP/CTC 切片引擎做分析，导入切点/文本；
//   - 可视化时间轴：波形 + 频谱 + 缩放/平移 + 选中/播放；
//   - 区间列表 ↔ 文本列表联动；异常切片文字/颜色提示；
//   - 导出龙猫切片 / GSV 训练清单 / 切点 JSON，并可加载切点 JSON。

namespace voc::ui {

// 指针坐标相对时间轴。手势只有视口和定位两种输出，不持有工程或区间的可写引用。
struct TimelineInput {
    float x{}, y{}, width{}, ruler_bottom{}, bar_top{}, min_thumb{}, threshold{};
    bool inside{}, active{}, left_press{}, middle_press{}, left_down{}, middle_down{};
    float wheel{};
};

struct TimelineGesture {
    enum class Source { None, Ruler, Body, Middle, Scrollbar };
    Source source = Source::None;
    float origin_x{}, origin_y{}, grab{};
    double initial_start{};
    bool moved = false;

    struct Seek { double time; bool select; };
    std::optional<Seek> update(const TimelineInput& input, double duration, double& start, double& span);
};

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
    // 原文只读，按切片流水线的空行规则分段。行号不随过滤和漏句变化。
    std::string script_path, script_error;
    std::vector<std::string> script_blocks;
    std::vector<int> script_rows;
    int linked_blocks = 0;
    int draft_selected = -1;
    bool show_boundaries = true;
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
	std::mutex preprocess_mutex;
	std::atomic<bool> asr_running{false};
	std::atomic<bool> asr_done{false};
	std::string asr_phase;
	std::string asr_error;
	std::vector<SliceCut> asr_cuts;
	std::vector<SliceCut> draft_cuts;   // 流式展示的草稿区间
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
	int audio_pending_action = 0;   // 1 = 独立 ASR，2 = 有台词对齐
	FileIdentity source_identity, pending_identity;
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
	TimelineGesture gesture;
	unsigned int last_timeline_frame = 0;
	bool review_only = false, show_excluded = false;
	bool expand_settings = false;
	std::map<int, std::vector<mk::Color32>> spectrum_levels;
	bool can_edit = false;
	SliceEdit draft;
	struct Undo { std::vector<SliceCut> cuts; int selection; };
	std::deque<Undo> history;
	double playhead = 0.0;
	bool playing = false;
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
	float excluded_scroll = 0.f;

	// —— 控件树 ——
	using RoleRow = mk::HBox<mk::Id("swRoleRow"),
		mk::Label<mk::Id("swRoleLabel")>,
		mk::Combo<mk::Id("swRole")>,
		mk::CheckBox<mk::Id("swForceAsr")>,
		mk::Button<mk::Id("swReloadScript")>,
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
		mk::Button<mk::Id("swSettings")>,
		mk::Button<mk::Id("swPlay")>,
		mk::Button<mk::Id("swStop")>,
		mk::Label<mk::Id("swSpeedLabel")>,
		mk::Combo<mk::Id("swSpeed")>,
		mk::CheckBox<mk::Id("swBoundaries")>,
		mk::Spacer<mk::Id("swPlayGrow")>,
		mk::Label<mk::Id("swTime")>>;

	using ListsRow = mk::HBox<mk::Id("swLists"),
		mk::ChildRegion<mk::Id("swIntervals")>,
		mk::ChildRegion<mk::Id("swTexts")>>;

	using ReviewRow = mk::HBox<mk::Id("swReview"),
		mk::CheckBox<mk::Id("onlyIssues")>,
		mk::CheckBox<mk::Id("excluded")>,
		mk::Spacer<mk::Id("grow")>,
		mk::Button<mk::Id("listen")>,
		mk::Button<mk::Id("adjust")>,
		mk::Button<mk::Id("merge")>,
		mk::Button<mk::Id("undo")>>;

	template<mk::FixedString Id>
	using EdgeRow = mk::HBox<Id,
		mk::Label<mk::Id("caption")>,
		mk::InputTextString<mk::Id("ms")>,
		mk::Button<mk::Id("back50")>, mk::Button<mk::Id("back10")>,
		mk::Button<mk::Id("forward10")>, mk::Button<mk::Id("forward50")>,
		mk::Button<mk::Id("head")>, mk::Button<mk::Id("listen")>>;

	using EditRow = mk::HBox<mk::Id("swEdit"),
		mk::Label<mk::Id("caption")>,
		mk::InputTextString<mk::Id("text")>,
		mk::InputTextString<mk::Id("right")>,
		mk::CheckBox<mk::Id("link")>,
		mk::Button<mk::Id("apply")>, mk::Button<mk::Id("discard")>>;

	using Footer = mk::HBox<mk::Id("swFooter"),
		mk::Button<mk::Id("swAddCut")>,
		mk::Button<mk::Id("swDeleteCut")>,
		mk::Spacer<mk::Id("swFooterGrow")>,
		mk::Button<mk::Id("swLoadJson")>,
		mk::Button<mk::Id("swSaveJson")>,
		mk::Button<mk::Id("swExportGsv")>,
		mk::Button<mk::Id("swExportLongcat")>>;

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
		ReviewRow,
		EdgeRow<mk::Id("swFirst")>,
		EdgeRow<mk::Id("swLast")>,
		EditRow,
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
	bool check_timeline(const std::string& directory);

private:
	void rescan_characters();
    void load_script(const std::string& media = {});
    void rebuild_links();
    void focus_row(int index);
    void select_script(int block);
    bool streaming() const { return was_analyzing && !draft_cuts.empty(); }
	void start_analysis();
	void start_asr_analysis();
	void start_alignment();
	void start_preprocess(const std::string& media, const std::string& text_path);
	void poll_preprocess();
	void refresh_uvr_presets();
	void poll_asr();
	void import_result();
	void accept_analysis(std::vector<SliceCut> cuts, std::vector<std::string> excluded);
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
	void play_range(double start, double end, double speed);
	void stop_preview();
	void begin_edit(SliceAction action);
	void commit_edit();
	void undo_edit();
	void reset_editing();
	void navigate(const TimelineInput& input);
	int list_index(int row) const;
	int list_size() const;
	int selected_row() const;
	void select_cut(int index, bool center_texts);

    // Destroy workers before the state receiving their completions.
    tasks::Lane asr_thread, preprocess_thread, audio_thread;
};

} // namespace voc::ui

}
