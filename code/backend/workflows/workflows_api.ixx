export module voc.workflows;
import std;
export import voc.compute.gsv.synthesis;
import voc.compute.gsv.synthesis_service;
export import voc.inference.longcat;
export import voc.audio.playback.preview;
export import voc.inference.service.rvc;
export import voc.inference.service.rvc.model_tools;
export import voc.tasks.tasks;
export import voc.training.service;
export import voc.workflows.app_log;
export import voc.workflows.app_feedback;
export import voc.workflows.controllers.rvc_model_tool;
export import voc.workflows.assets.models;
export import voc.workflows.assets.history.result_catalog;
export import voc.workflows.assets.voices.voice_library;
export import voc.workflows.enhancement.separation_job;
export import voc.workflows.settings.config;
export import voc.workflows.synthesis.longcat.plan;
export import voc.workflows.workshop.voice_export;

export extern "C++" {

// 应用状态：配置 / 音色库 / 进程内推理 / 结果列表 / 日志。
// 只做数据与流程，不碰绘制；UI 层每帧读它、调它。

namespace voc {

// 进度规则与阶段枚举定义在无推理依赖的纯模块中；这里保留 voc::Phase 供旧调用方/GUI 使用。
using Phase = workflows::longcat::Phase;

const char* phase_title(Phase p);

struct RunState {
	Phase phase = Phase::Idle;
	int step = 0;
	int steps = 0;
	int chunk = 0;              // 当前段（1 起；0 = 分段计划还没到）
	int chunks = 0;             // 总段数（0 = 尚未规划）
	double total_seconds = 0.0; // 计划预计音频总时长（秒）
	float chunk_seconds = 0.0f; // 当前段预计音频时长（秒）
	float step_seconds = 0.0f;
	double started_at = 0.0;
	double ended_at = 0.0;
	float progress = 0.0f;   // 目标进度 0..1

	bool ok = false;
	std::string error;
	std::string out_path;

	bool active() const {
		return phase != Phase::Idle && phase != Phase::Done && phase != Phase::Failed && phase != Phase::Cancelled;
	}
	double elapsed() const { return (ended_at > 0.0 ? ended_at : now_seconds()) - started_at; }
	static double now_seconds();
};

// 音色工厂（raw → 音色库）的运行状态
struct FactoryState {
	bool running = false;
	int done = 0;
	int total = 0;
	std::string character;
	std::string phase = "待命";
	int voices = 0;
	int blocks = 0;
	int skipped_confidence = 0;
	int skipped_short = 0;
	int skipped_quality = 0;
	int failed = 0;
	double mean_confidence = 0.0;
	double median_confidence = 0.0;
	std::deque<LogLine> lines;   // 独立于主日志
	std::vector<SliceCut> cuts;
	std::vector<std::string> excluded;
	bool cancelled = false;
	std::vector<vocsp::PartialCut> partial_cuts;   // 流式展示：本帧新到的区间

	bool active() const { return running; }
	float progress() const { return total > 0 ? static_cast<float>(done) / static_cast<float>(total) : 0.0f; }
};

// RVC 变声页的运行状态（与生成/工厂分开）
struct RvcState {
	bool running = false;
	std::string phase = "待命";   // 阶段文案（准备 / 加载模型 / 推理中 / 完成）
	float progress = 0.0f;        // 目标进度 0..1

	bool done = false;
	bool failed = false;
	std::string error;
	std::string out_path;
	float audio_seconds = 0.0f;   // 输出音频时长（批量时所有产物之和）
	double elapsed_seconds = 0.0;
	std::deque<LogLine> lines;    // 独立于主日志
	// —— 目录批处理（task-32；单文件时 batch=false, total=1）——
	bool batch = false;
	int batch_total = 0;
	int batch_ok = 0;
	int batch_skipped = 0;
	int batch_failed = 0;
	std::vector<std::string> batch_outputs;    // 成功写出的产物（进生成记录）
	std::vector<std::string> batch_failures;   // "<输入>：<错误>"
	std::string summary;                       // 结束汇总文案

	bool active() const { return running; }
};

// RVC 训练页状态（纯 C++ 训练链）
struct RvcTrainState {
	bool running = false;
	std::string phase = "待命";
	float progress = 0.0f;

	bool done = false;
	bool failed = false;
	bool cancelled = false;
	std::string error;
	std::string model_path;
	std::string index_path;
	std::string dataset_manifest;
	std::string checkpoint_dir;
	std::filesystem::file_time_type dataset_modified{};
	int segments = 0;
	int epoch = 0;
	int epochs = 0;
	float loss = 0.0F;
	float mel_loss = 0.0F;
	RvcTrainDiagnostics diagnostics;
	double elapsed_seconds = 0.0;
	std::deque<LogLine> lines;
	// —— R07/R13/R22：训练有效更新、实际设备与取消终态（WS3 从 RvcTrainOutcome 映射，纯增字段）——
	std::string device;                    // 实际执行设备："cpu" / "cuda" / "cuda:N"；空 = 未知
	int device_index = -1;                 // 实际使用的 CUDA 卡号；CPU/未知 = -1
	std::string device_fallback_reason;    // 从 CUDA 回退 CPU 的结构化原因（未回退为空）
	std::int64_t effective_updates = 0;    // 本次训练实际执行的 optimizer.step() 次数
	std::int64_t skipped_updates = 0;      // AMP 因非有限梯度跳过的更新次数
	std::int64_t pending_gradients = 0;    // 结束时已累积但尚未 step 的批次数
	bool deliverable = false;              // 本次成功是否产出可交付产物（零有效更新 = false）
	bool no_effective_update = false;      // 训练结束但本次有效更新为 0（不发布权重，仅诊断断点）
	bool cancel_requested = false;         // 宿主已请求取消（与最终完成/已停止区分）
	int terminal = 0;                      // RvcTrainTerminal 枚举值（0=Failed,1=Completed,2=CompletedAfterCancelRequest,3=Stopped,4=NoEffectiveUpdate）

	bool active() const { return running; }
};

// RVC 实时变声页状态（src/audio/realtime_host 线程 → UI 只读镜像；每帧 App::poll_realtime 刷新）
struct RealtimeState {
	bool running = false;    // 主机 worker 线程忙（加载或运行）
	bool loading = false;
	bool ready = false;
	bool failed = false;
	std::string phase = "待命";
	std::string error;
	std::string input_device;
	std::string output_device;
	std::string device_label;   // 例："CUDA fp16 · ... + CUDA Graph"
	std::string f0_name = "rmvpe";
	std::string mode_name = "输出变声";
	std::string index_path;
	int sample_rate = 0;
	int block_frames = 0;
	int buffer_frames = 0;
	bool exclusive = false;
	bool cuda = false;
	bool fp16 = false;
	bool cuda_graphs = false;
	std::uint64_t captured_blocks = 0;
	std::uint64_t processed_blocks = 0;
	std::uint64_t rendered_blocks = 0;
	std::uint64_t dropped_blocks = 0;
	std::uint64_t underrun_blocks = 0;
	double last_infer_ms = 0.0;
	double avg_infer_ms = 0.0;
	double max_infer_ms = 0.0;
	double output_latency_ms = 0.0;
	double algo_latency_ms = 0.0;
	double elapsed_seconds = 0.0;

	// 状态卡摘要（右卡首行大字）
	std::string name_line() const {
		if (failed) return "失败";
		if (ready) return "运行中";
		if (loading) return "启动中";
		return "待命";
	}
	std::string engine_line() const {
		if (device_label.empty()) return "—";
		std::string text = std::string(cuda ? "CUDA" : "CPU") + " · " + (fp16 ? "fp16" : "fp32");
		text += cuda_graphs ? " · CUDA Graph" : " · eager";
		return text;
	}
};

// GPT-SoVITS v5 语音合成页状态（gsv_engine，进程内；与 TVS 引擎独立）
struct GsvState {
	unsigned semantic_blocks = 0;
	enum class Phase { Idle, Loading, Preparing, Generating, Done, Failed, Cancelled };

	Phase phase = Phase::Idle;
	std::string phase_text;
	bool running = false;       // 加载/编码参考音/生成任一阶段进行中
	float progress = 0.0f;      // 目标进度 0..1

	bool done = false;
	bool failed = false;
	bool loaded = false;        // gsv 模型已加载
	bool reference_ready = false;  // 参考音已编码
	std::string error;
	std::string out_path;
	double audio_seconds = 0.0;
	double started_at = 0.0;
	double ended_at = 0.0;
	int chunks = 0;             // 分段计划总段数
	int chunk = 0;              // 当前段（1 起）
	std::deque<LogLine> lines;  // 本页日志（与主日志分开）

	bool active() const { return running; }
	double elapsed() const { return (ended_at > 0.0 ? ended_at : now_seconds()) - started_at; }
	static double now_seconds();
};

// 模型 / 音色加载状态：与生成分离，由用户显式触发「加载模型」
struct EngineState {
	enum class State { Idle, Loading, Ready, Failed };

	State state = State::Idle;
	std::string stage_text = "未加载";   // 加载阶段的文案
	std::string models_dir;              // 已加载的模型目录
	std::string voice_dir;               // 已加载（已编码）的音色目录
	std::string encoder;                 // 已加载的 VAE 编码器文件名
	std::string error;
	double started_at = 0.0;
	double done_at = 0.0;
	float progress = 0.0f;               // 加载进度 0..1

	bool loading() const { return state == State::Loading; }
	bool ready() const { return state == State::Ready; }
	bool failed() const { return state == State::Failed; }
};

// 模型文件清单（设置页「模型管理」与运行时检查用）
// 真实 RVC 模型工具 Runner 的控制器策略适配：向 BasicRvcModelToolController 暴露 DTO 与统一入口；
// RvcModelToolRunner 实例由适配器（进而由 RvcModelToolController）拥有。
struct RvcModelToolRunnerAdapter {
	using Options = RvcModelToolOptions;
	using Outcome = RvcModelToolOutcome;
	using Progress = RvcProgress;
	using LogEntry = RvcLogLine;

	RvcModelToolRunner rvc_tool_runner;

	static const char* tool_name(RvcModelToolKind kind) { return model_tool_name(kind); }
	bool start(RvcModelToolOptions options) { return rvc_tool_runner.start(std::move(options)); }
	void cancel() { rvc_tool_runner.cancel(); }
	bool busy() const { return rvc_tool_runner.busy(); }
	std::vector<RvcLogLine> drain_lines() { return rvc_tool_runner.drain_lines(); }
	bool take_progress(RvcProgress& out) { return rvc_tool_runner.take_progress(out); }
	bool take_outcome(RvcModelToolOutcome& out) { return rvc_tool_runner.take_outcome(out); }
};

using RvcModelToolController = BasicRvcModelToolController<RvcModelToolRunnerAdapter>;

// 应用状态聚合根：本身只保留组合、生命周期与流程编排；日志/状态/轻提示由 AppLog/AppFeedback 基类拥有，
// 后台任务由独立控制器（自有 runner、UI 状态与流程逻辑）拥有，App 仅暴露源兼容入口。
struct App : public AppLog, public AppFeedback {
	App();
	AppConfig cfg;
	VoiceLibrary library;
	std::size_t library_revision = 0;
    std::size_t results_revision = 0;
	inference::longcat::LongCatSession runner;   // LongCat 服务会话：后台任务/事件队列由服务拥有，宿主线程 drain
	FactoryRunner factory_runner;
	FactoryState factory;
	// 语音切片（龙猫模块）：与音色工厂共用 vocsp 流水线，slice_only 模式只输出切片
	FactoryRunner slice_runner;
	FactoryState slice;
	std::string slice_input;    // 原始素材目录（每个角色一个子文件夹）
	std::string slice_output;   // 切片输出目录






	RvcRunner rvc_runner;
	RvcState rvc;
	std::string rvc_input;   // RVC 页输入音频或目录（运行期状态，不持久化）
	std::vector<std::string> rvc_inputs;  // 从不同目录选取的批量文件
	// 批量转换选项（页面勾选框写入；仅运行期状态，不持久化）
	bool rvc_batch_recursive = false;
	bool rvc_batch_overwrite = true;
	// 模型工具（merge / extract-small）：RvcModelToolController 自有 runner/状态/日志；
	// 下面两个引用仅是 GUI/旧调用点的源兼容别名，不拥有任何状态。
	RvcModelToolController rvc_model_tool;
	RvcModelToolRunner& rvc_tool_runner = rvc_model_tool.runner.rvc_tool_runner;
	RvcToolState& rvc_tool = rvc_model_tool.rvc_tool;
	// RVC 音源分离（页面私有线程的只读镜像；底部状态栏显示用）
	SeparationJob rvc_separation;
	RvcTrainRunner rvc_train_runner;
	RvcTrainState rvc_train;
	// RVC 实时变声（WASAPI 设备链路 + RealtimeEngine；线程在 audio::RealtimeHost）
	audio::RealtimeHost realtime_host;
	RealtimeState realtime;
	GsvState gsv;
    bool gsv_training_busy() const { return training_job.busy(); }
    TrainingStatus gsv_training_status() const { return training_job.snapshot(); }
    void start_gsv_training(gsv::train::TrainingJobOptions options, std::string label, bool gpu_available);
    void cancel_gsv_training() { training_job.cancel(); }

private:
    TrainingJob training_job;

public:


	RunState run;
	EngineState engine;              // 模型加载状态（与 run 分开）






	std::vector<ResultItem> results;
	// R17：本进程内成功产物登记表（绝对路径 + 模块 + 任务来源）。输出页结果 = 目录扫描 ∪ 登记表，
	// 按规范化路径去重；自定义输出目录/递归子目录的产物即使不在默认目录也能显示。
	// 登记表只在内存里：进程重启后为空，此时输出页只显示默认目录扫描结果（由文档说明该口径）。
	std::vector<ResultItem> registered_results;
	void register_results(const std::vector<std::string>& paths, std::string_view module, std::string_view origin);
	// 将登记表并入当前 results（去重 + 按 write_time 排序）；不触发目录扫描。

	std::string script;   // 台词唯一来源（编辑器 InputTextString 直接写回）

	std::string selected_voice;
	std::string selected_result;
	std::string out_name;

	AudioClip clip;
	Peaks clip_peaks;
	std::string clip_path;
	bool clip_playing = false;

	bool dirty_settings = false;

	// —— 生命周期 ——
    void init(const std::function<void()>& apply_startup_options = {});
    void poll(bool refresh_model_catalog = false);
	void shutdown();
	bool save_settings();

	// —— 模型加载（与生成分开）——
	bool load_engine(bool discard_previous = false);                         // 只加载模型 + 编码音色，不生成
	bool reload_engine();                       // 强制卸载后重新加载
	void invalidate_engine(std::string reason); // 模型目录 / 音色 / 编码器变化后调用
	bool engine_loaded_current() const;         // 已加载状态是否匹配当前配置
	bool can_load() const;
	bool can_unload() const;                    // 已加载且引擎空闲 → 可卸载
	bool unload_engine();                       // 卸载模型（释放内存，保留配置）
	std::string model_summary() const;          // 例：dit_lt256_pkg · LT=256 TL=256
    ModelCatalog models;
    void refresh_models();

	// —— 操作 ——
	bool start_run();
	void cancel_run();
	bool start_factory();
	void cancel_factory();
	void poll_factory();
	bool start_slicing(vocsp::EditorInput editor = {});
	void cancel_slicing();
	void poll_slicing();

	// —— RVC 变声 ——
	bool rvc_can_run() const;
	bool start_rvc();
	void cancel_rvc();
	void poll_rvc();
	void request_rvc_speakers(std::string model);
	std::optional<std::expected<RvcModelSpeakerInfo, std::string>> poll_rvc_speakers();

	// —— RVC 模型工具（merge / extract-small）——
	// 逻辑/所有权在 RvcModelToolController；以下入口保留旧 App 签名，GUI/CLI 源兼容。
	bool start_rvc_model_tool(RvcModelToolOptions options) { return rvc_model_tool.start_rvc_model_tool(std::move(options)); }
	void cancel_rvc_model_tool() { rvc_model_tool.cancel_rvc_model_tool(); }
	bool rvc_tool_busy() const { return rvc_model_tool.rvc_tool_busy(); }
	void poll_rvc_model_tool() { rvc_model_tool.poll_rvc_model_tool(); }

	// —— GPT-SoVITS 语音合成 ——
	struct GpuSupport { bool infer = false, train = false; std::string error; };
    std::optional<GpuSupport> gsv_support;
    void probe_gsv_device();
    bool gsv_busy() const;
    bool gsv_models_ready() const;      // 模型目录文件齐全
	bool gsv_can_run() const;
	bool start_gsv();                   // 加载/编码参考音/生成 自动串接
	void request_gsv_weight_reload();
	// 输出格式编码器探测（结果写日志+toast）
	void probe_rvc_output_formats();
	void cancel_gsv();
	void poll_gsv();
	void poll_gsv_gpu();
	voc::compute::gsv::Request make_gsv_request() const;

	// —— RVC 训练 ——
	std::string rvc_train_base_path() const;
	std::string rvc_train_discriminator_path() const;
	bool rvc_train_can_run(RvcTrainStage stage = RvcTrainStage::All) const;
	bool start_rvc_train(RvcTrainStage stage = RvcTrainStage::All);
	void cancel_rvc_train();
	void poll_rvc_train();

	// —— RVC 实时变声 ——
	bool realtime_can_run() const;
	bool start_realtime();
	void stop_realtime();
	void poll_realtime();
	int run_realtime_selftest() const;
	audio::RealtimeHostConfig make_realtime_config() const;
	bool catalog_ready() const {
		return !config_loading_ && !initial_voice_scan_ && !initial_result_scan_ && !scanning_models_;
	}
	// R18：配置（含默认模型目录探测）在后台加载；无窗口自检等同步入口可据此等待就绪。
	bool config_loading() const { return config_loading_; }
	void import_script(const std::string& path);
	void rescan_library();
	void rescan_results();
	// R18：启动配置读取在后台任务完成（含默认模型目录探测），就绪后应用并刷新目录列表。
	void poll_config();
	void apply_config(AppConfig loaded);
	void select_voice(const std::string& dir, bool reload_if_ready = false);
	void select_result(const std::string& path);
	void load_clip(const std::string& path);   // 加载参考/结果波形（WAV 直读，非 WAV 走 FFmpeg）
	// 试听当前选中的生成结果：WAV 直接播；其它格式先解码成 24k WAV 临时文件再播
	bool start_result_playback(std::string& error);
	// set_status / toast / log_ui / take_toast / append_log / append_audit* 由 AppLog、AppFeedback 基类提供。

	// —— 查询 ——
	const VoiceProfile* voice() const;
	const ResultItem* result() const;
	bool engine_ready() const;             // 模型目录就位（引擎已编进本进程）
	float estimate_seconds(const std::string& text) const;
	int estimate_chunks(const std::string& text) const;
	double eta_seconds() const;
	std::string suggested_out_name() const;
	std::string text_trimmed() const;
	bool can_run() const;
    bool editing_locked() const { return runner.busy() || run.active() || factory.active(); }
    bool can_select_voice() const { return !editing_locked() && !engine.loading(); }

    bool initial_voices_loading() const { return initial_voice_scan_; }
    bool initial_results_loading() const { return initial_result_scan_; }
    bool model_catalog_scanning() const { return scanning_models_; }
    bool realtime_transitioning() const { return starting_realtime_ || stopping_realtime_; }

private:
	tasks::Latest<std::expected<RvcModelSpeakerInfo, std::string>> rvc_speakers_task_;
	tasks::Latest<AppConfig> config_job_;
	std::function<void()> startup_options_;
	bool config_loading_ = false;
	void apply_loaded(bool ok, bool cancelled, const std::string& error);
	void flush_invalidate();
	void poll_models(bool refresh_model_catalog = false);
    void poll_assets();
    struct ScriptImport { std::string filename, original, text; };
    tasks::Latest<ScriptImport> script_job_;
    tasks::Latest<VoiceLibrary> voice_job_;
    struct ResultScan {
        std::vector<ResultItem> registered;
        std::vector<ResultItem> merged;
    };
    tasks::Latest<ResultScan> result_job_;
    tasks::Latest<audio::Preview> wave_job_;
    std::shared_ptr<audio::PreviewFile> preview_file_;
    std::string wave_path_;
    bool wave_loading_ = false, play_when_loaded_ = false;
    bool initial_voice_scan_ = true, initial_result_scan_ = true;
    tasks::Latest<ModelCatalog> model_job_;
    std::string model_key_;
    bool scanning_models_ = false;
    double next_model_scan_ = 0.0;

	inference::GsvSynthesisSession gsv_session_;
	voc::compute::gsv::Request gsv_req_;
	void log_gsv_cpu_mode(inference::GsvCpuMode mode);
	void report_gsv_fallback(const inference::GsvStart& started);
	tasks::Latest<GpuSupport> gpu_probe_;
    bool probing_gpu_ = false, waiting_gsv_start_ = false;
    bool gsv_weight_reload_pending_ = false;
    struct GsvFrontendResult {
        std::string models, frontend, warning;
        bool preload = false;
    };
    tasks::Latest<GsvFrontendResult> gsv_frontend_job_;
    bool preparing_gsv_frontend_ = false;
    void prepare_gsv_frontend(bool preload);
    bool start_prepared_gsv();
	bool gsv_preloading_ = false;
	void preload_gsv_weights();
	void finish_gsv_preload();

	tasks::Latest<bool> realtime_command_;
    bool starting_realtime_ = false;
    bool stopping_realtime_ = false;
    bool realtime_failure_logged_ = false;
	bool invalidate_pending_ = false;
	std::string invalidate_reason_;

	void apply_update(const inference::longcat::Update& update);
	void apply_stage(inference::longcat::Stage stage);
	void finish_run(bool ok, bool cancelled, const std::string& error);
};

} // namespace voc

namespace voc {
double now_since_start();
std::string env_utf8(const char *name);

// —— 编译期源兼容断言：GUI/CLI 既有表达式在 App 上仍然成立（不构建/不运行 GUI，只在此静态核对）——
namespace app_source_compat_checks {

template <class A>
concept LogFeedbackSurface = requires(A& a, const A& ca, std::string text, int level) {
	std::is_base_of_v<AppLog, A> && std::is_base_of_v<AppFeedback, A>;
	{ a.log_lines } -> std::same_as<std::deque<LogLine>&>;
	{ ca.log_lines.size() } -> std::convertible_to<std::size_t>;
	{ &a.log_lines } -> std::same_as<std::deque<LogLine>*>;
	a.log_lines.clear();
	{ ca.status } -> std::same_as<const std::string&>;
	a.status = text;
	{ a.append_log(text, level) };
	{ a.append_audit(text) };
	{ a.append_audit_once(text, text) };
	{ a.log_ui(text) };
	{ a.log_ui(text, level) };
	{ a.set_status(text) };
	{ a.toast(text) };
	{ a.take_toast() } -> std::same_as<std::string>;
};

template <class A>
concept RvcToolSurface = requires(A& a, const A& ca, RvcModelToolOptions options) {
	{ a.rvc_tool } -> std::same_as<RvcToolState&>;
	// rvc_tool is a non-owning reference alias to the controller-owned state;
	// accessing it through const App still names the mutable referred object.
	{ ca.rvc_tool } -> std::same_as<RvcToolState&>;
	{ a.rvc_tool_runner } -> std::same_as<RvcModelToolRunner&>;
	{ ca.rvc_tool_runner.busy() } -> std::same_as<bool>;
	{ a.rvc_tool.running } -> std::same_as<bool&>;
	{ a.rvc_tool.progress } -> std::same_as<float&>;
	{ a.rvc_tool.phase } -> std::same_as<std::string&>;
	{ a.rvc_tool.lines } -> std::same_as<std::deque<LogLine>&>;
	{ a.start_rvc_model_tool(std::move(options)) } -> std::same_as<bool>;
	{ a.cancel_rvc_model_tool() };
	{ ca.rvc_tool_busy() } -> std::same_as<bool>;
	{ a.poll_rvc_model_tool() };
};

static_assert(LogFeedbackSurface<App>);
static_assert(RvcToolSurface<App>);

} // namespace app_source_compat_checks

} // namespace voc

}
