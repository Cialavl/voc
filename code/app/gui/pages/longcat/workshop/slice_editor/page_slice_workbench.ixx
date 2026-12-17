export module voc.gui.pages.longcat.workshop.slice_editor.page_slice_workbench;
import std;
export import voc.workflows.workshop;
import mkui;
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

struct SliceWorkbenchPage;

struct SliceTimeline : mk::ChildRegion<"swTimeline"> {
    std::vector<float> peak_values, spectrum;
    int spectrum_columns = 0;
    static constexpr int spectrum_bands = 12;
    std::map<int, std::vector<mk::Color32>> spectrum_levels;
    double view_start = 0, view_span = 0;
    TimelineGesture gesture;
    unsigned int last_timeline_frame = 0;
    bool show_boundaries = true;
    void paint(SliceWorkbenchPage& page, const Rect& area);
};

struct IntervalList : mk::ChildRegion<"swIntervals"> {
    float interval_scroll = 0;
    int last_interval_selected = -2;
    void paint(SliceWorkbenchPage& page, const Rect& area);
};

struct ScriptList : mk::ChildRegion<"swTexts"> {
    float text_scroll = 0, excluded_scroll = 0;
    bool center_text_selection = false;
    void paint(SliceWorkbenchPage& page, const Rect& area);
};

struct RolePicker : mk::SearchCombo<"swRole"> {
    using Scan = tasks::Latest<std::vector<std::string>>;
    std::unique_ptr<Scan> scan = std::make_unique<Scan>();
    bool scanning = false;
    int index = 0;

    std::string character() const {
        return index >= 0 && index < std::ssize(items.get()) ? items.get()[index] : std::string{};
    }

    void populate(std::vector<std::string> names, const std::string& preferred) {
        const auto it = std::ranges::find(names, preferred);
        index = static_cast<int>(it - names.begin());
        if (it == names.end()) {
            if (!preferred.empty()) names.push_back(preferred);
            else index = 0;
        }
        items = std::move(names);
    }
};

struct UvrPicker : mk::SearchCombo<"swUvrPreset"> {
    void refresh(const std::string& configured, std::string& error);
    using Presets = std::vector<std::pair<std::string, std::filesystem::path>>;
    std::unique_ptr<tasks::Latest<Presets>> scan = std::make_unique<tasks::Latest<Presets>>();
    std::optional<std::string> directory;
    bool scanning = false;
    std::vector<std::filesystem::path> paths;
    int index = 0;
};

namespace slice_workbench_ui {
using namespace Mk::ui;
using Mk::ui::button;
using Mk::ui::card;

inline auto roleRowUI() {
    return row("swRoleRow"_id).children(
        label("swRoleLabel"_id, "角色"),
        widget<RolePicker>(),
        checkBox("swForceAsr"_id),
        button("swReloadScript"_id, "重读原文"),
        button("swAnalyze"_id, "分析"),
        button("swCancel"_id, "取消"));
}

inline auto preprocessRowUI() {
    return row("swPreFields"_id).children(
        label("swPreLabel"_id, "预处理"),
        checkBox("swUvr"_id),
        checkBox("swDenoise"_id),
        spacer("swPreGrow"_id));
}

inline auto preprocessConfigRowUI() {
    return row("swPreCfgRow"_id).children(
        label("swUvrPresetLabel"_id, "UVR 预设"),
        widget<UvrPicker>(),
        spacer("swPreCfgGrow"_id));
}

inline auto playRowUI() {
    return row("swPlayFields"_id).children(
        button("swSettings"_id, ""),
        button("swPlay"_id, "播放区间"),
        button("swStop"_id, "停止"),
        label("swSpeedLabel"_id, "倍速"),
        combo("swSpeed"_id),
        checkBox("swBoundaries"_id),
        spacer("swPlayGrow"_id),
        label("swTime"_id, ""));
}

inline auto listsRowUI() {
    return row("swLists"_id).children(
        widget<IntervalList>(),
        widget<ScriptList>());
}

inline auto reviewRowUI() {
    return row("swReview"_id).children(
        checkBox("onlyIssues"_id),
        checkBox("excluded"_id),
        spacer("grow"_id),
        button("listen"_id, "试听选中"),
        button("editText"_id, "修改文本"),
        button("adjust"_id, "调整边界"),
        button("merge"_id, "合并到上一段"),
        button("undo"_id, "撤销"));
}

inline auto editRowUI() {
    return row("swEdit"_id).children(
        label("caption"_id, ""),
        inputTextString("text"_id),
        inputTextString("right"_id),
        checkBox("link"_id),
        button("apply"_id, ""),
        button("discard"_id, "取消"));
}

inline auto footerUI() {
    return row("swFooter"_id).children(
        button("swAddCut"_id, "在播放头切分"),
        button("swDeleteCut"_id, "删除并留空"),
        spacer("swFooterGrow"_id),
        button("swLoadJson"_id, "打开工程"),
        button("swSaveJson"_id, "保存工程"),
        button("swExportGsv"_id, "导出 GSV 清单"),
        button("swExportLongcat"_id, "生成音色包"));
}

inline auto edgeRowUI(auto id, const char* caption, const char* setHead) {
    return row(id).children(
        label("caption"_id, caption),
        inputTextString("ms"_id),
        button("back50"_id, "-50"), button("back10"_id, "-10"),
        button("forward10"_id, "+10"), button("forward50"_id, "+50"),
        button("head"_id, setHead), button("listen"_id, "前后连听"));
}

struct PlaybackControls {
    Mk::View<PlaybackControls> ui;
    auto layout() { return playRowUI(); }
    void connect(SliceWorkbenchPage& page);
    bool playing = false;
    double play_start = 0., play_duration = 0.;
	int speed_index = 2;     // 0.5 / 0.75 / 1 / 1.25 / 1.5 / 2
	struct SlicePreview {
        std::shared_ptr<audio::PreviewFile> file;
        double start{}, end{}, seconds{};
    };
    std::unique_ptr<tasks::Latest<SlicePreview>> preview_job = std::make_unique<tasks::Latest<SlicePreview>>();
    std::shared_ptr<audio::PreviewFile> playing_file;
    bool preparing_preview = false;
};

struct Preprocessing {
    Mk::View<Preprocessing> ui;
    auto layout() { return preprocessRowUI(); }
    void init();
    bool use_uvr = false, use_denoise = false;
    bool running = false;
    std::string media, text_path;
    std::unique_ptr<tasks::Latest<std::string>> job = std::make_unique<tasks::Latest<std::string>>();
};

inline auto controlsUI(SliceWorkbenchPage& page) {
    return column("swControls"_id).children(
        customWidget("swTitle"_id, [] { return SectionTitle{}; }),
        customWidget("swRaw"_id, [] { return LocalPath{}; }),
        customWidget("swOutput"_id, [] { return LocalPath{}; }),
        roleRowUI(),
        component("swPreRow"_id, Preprocessing{}),
        preprocessConfigRowUI(),
        customWidget("swDenoiseWeight"_id, [] { return LocalPath{}; }),
        widget<SliceTimeline>(),
        component("swPlayRow"_id, PlaybackControls{}).connect(page),
        edgeRowUI("swFirst"_id, "起点 (ms)", "播放头设为起点"),
        edgeRowUI("swLast"_id, "终点 (ms)", "播放头设为终点"),
        editRowUI(),
        reviewRowUI(),
        listsRowUI(),
        footerUI(),
        textWrapped("swStatus"_id));
}

inline auto bodyUI(SliceWorkbenchPage& page) {
    return card("swCard"_id).child(controlsUI(page));
}

// Scroll 按子项的 hint 设置滚动范围。内容较少时让时间轴和列表占满视口。
struct Sheet {
    explicit Sheet(SliceWorkbenchPage& page) : root(bodyUI(page)) {}
    decltype(Mk::ui::part(bodyUI(std::declval<SliceWorkbenchPage&>()))) root;
    mk::ChromeSlot chromeSlot{};
    mk::Size hint(const mk::Size& available) const {
        return {available.w, std::max(available.h, mk::hintOf(root, available).h)};
    }
    decltype(auto) operator[](auto key) & { return root[key]; }
};

inline auto layout(SliceWorkbenchPage& page) {
    return scroll("swScroll"_id, customWidget("swSheet"_id, [&page] { return Sheet{page}; }));
}

} // namespace slice_workbench_ui

struct SliceWorkbenchPage {
    static constexpr int destination = screen::Slices;
    PageStatus status();

    VoiceSlicing workshop;
    DialogService& dialogs;
    const WindowAppearance& appearance;

    SliceWorkbenchPage(WorkspaceSettings& prefs, VoiceCatalog& voices, DialogService& files, const WindowAppearance& native)
        : workshop{prefs, voices}, dialogs(files), appearance(native) {}
    void notify(const auto& signal);
    void poll(bool) { if (workshop.slice.running) workshop.poll_slicing(); }
    decltype(auto) operator[](auto key) & { return root[key]; }

	// —— 工程/分析状态 ——
	SliceProject project;
	bool was_analyzing = false;
	std::string last_error;
    struct Transcript {
        std::string path, error;
        std::vector<std::string> blocks;
    };
    tasks::Latest<Transcript> script_job;
    bool reading_script = false, notify_script = false;
    // 原文只读，按切片流水线的空行规则分段。行号不随过滤和漏句变化。
    std::string script_path, script_error;
    std::vector<std::string> script_blocks;
    std::vector<int> script_rows;
    int linked_blocks = 0;
    int draft_selected = -1;
	bool force_asr = false;
    // 控件只在窗口线程更新。耗时任务只读输入快照，完成后交回结果。
    struct Phase {
        std::mutex mutex;
        std::string text;
        void set(std::string value) {
            const std::scoped_lock lock(mutex);
            text = std::move(value);
        }
        std::string read() {
            const std::scoped_lock lock(mutex);
            return text;
        }
    };
    std::shared_ptr<Phase> phase;
    bool asr_running = false;
    tasks::Latest<std::vector<SliceCut>> asr_job;
	std::vector<SliceCut> draft_cuts;   // 流式展示的草稿区间
	std::string last_analysis_summary;   // 最近一次分析/导入的完成摘要，状态栏持久显示
	int draft_done = 0;
	int draft_total = 0;
	int draft_stage = 0;

	// 异步载入音频 + 峰值/频谱（避免点「分析」时 UI 线程解码卡死）
    struct Decoded {
        FileIdentity identity;
        std::shared_ptr<const SliceSamples> pcm;
        SliceAudioInfo info;
        std::vector<float> peaks, spectrum;
        int columns = 0;
    };
    tasks::Latest<Decoded> decode_job;
    bool audio_loading = false;
    int audio_pending_action = 0;
    FileIdentity source_identity;
	int selected = -1;
	bool review_only = false, show_excluded = false;
	bool expand_settings = false;
	bool can_edit = false;
	SliceEdit draft;
	struct Undo { std::vector<SliceCut> cuts; int selection; };
	std::deque<Undo> history;
	double playhead = 0.0;
    void leave_preview();
    tasks::Latest<std::pair<bool, std::string>> export_job;
    bool exporting = false;
    tasks::Latest<SliceProject> import_job;
    bool importing = false;
    // 切片分析前的准备（角色列表/媒体查找/原稿读取/精修快照）放到后台任务。
    // 主线程只在轮询里应用结果，并按 analysis_generation 丢弃过期结果（目录/角色已切换）。
    struct AnalysisPrep {
        std::uint64_t generation = 0;
        std::string raw_dir, output_dir;
        std::vector<std::string> characters;
        std::string character;
        std::string media_path;
        Transcript transcript;
        std::string snapshot_path, snapshot_error;
        std::string text_path;
        std::string exception;
        bool force_asr = false;
        bool use_preprocess = false;
        FileIdentity source_identity;
        int action = 0;   // 1 = 直接 ASR；2 = 有台词对齐；0 = 先载入音频再决定
    };
    tasks::Latest<AnalysisPrep> prepare_job;
    bool preparing_analysis = false;
    std::uint64_t analysis_generation = 0;

	decltype(Mk::ui::part(slice_workbench_ui::layout(std::declval<SliceWorkbenchPage&>()))) root{slice_workbench_ui::layout(*this)};
    Mk::wg2::ChromeSlot chromeSlot{};
    auto& fields() { return root["swSheet"_id]["swControls"_id]; }
    auto& axis() { return fields()["swTimeline"_id]; }
    auto& intervals_view() { return fields()["swLists"_id]["swIntervals"_id]; }
    auto& script_view() { return fields()["swLists"_id]["swTexts"_id]; }
    auto& roles() { return fields()["swRoleRow"_id]["swRole"_id]; }
    auto& presets() { return fields()["swPreCfgRow"_id]["swUvrPreset"_id]; }
    auto& playback() { return fields()["swPlayRow"_id]; }
    auto& preprocessing() { return fields()["swPreRow"_id]; }

	Mk::EventSubscription ready;
    void init(Mk::EventBus& events);
    void load_defaults();
    void update();
	void draw(const Rect& rect);
	bool check_timeline(const std::string& directory);

private:
    friend class StartupHooks;
    friend struct slice_workbench_ui::PlaybackControls;
    friend struct SliceTimeline;
    friend struct IntervalList;
    friend struct ScriptList;
	void rescan_characters();
    void load_script(const std::string& media = {}, bool notify = false);
    void poll_sources();
    void rebuild_links();
    void focus_row(int index);
    void select_script(int block);
    bool streaming() const { return was_analyzing && !draft_cuts.empty(); }
	void start_analysis();
	void poll_analysis_prepare();
	void apply_analysis_prep(AnalysisPrep prep);
	void start_asr_analysis();
	void start_alignment();
	void start_preprocess(const std::string& media, const std::string& text_path);
	void poll_preprocess();
	void poll_asr();
	void import_result();
	void accept_analysis(std::vector<SliceCut> cuts, std::vector<std::string> excluded);
    void import_cuts(const std::string& path);
	void clear_loaded_audio();
	void reset_loaded_audio_state();
	void begin_audio_load(const std::string& media_path, int pending_action = 0);
    void cancel_analysis();
	void poll_audio_load();
	void play_selected(double speed);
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

};

inline void SliceWorkbenchPage::notify(const auto& signal) {
    workshop.notify(signal);
    roles().scan->set_completion_signal(signal);
    presets().scan->set_completion_signal(signal);
    playback().preview_job->set_completion_signal(signal);
    preprocessing().job->set_completion_signal(signal);
    script_job.set_completion_signal(signal);
    prepare_job.set_completion_signal(signal);
    asr_job.set_completion_signal(signal);
    decode_job.set_completion_signal(signal);
    import_job.set_completion_signal(signal);
    export_job.set_completion_signal(signal);
}

} // namespace voc::ui

}
