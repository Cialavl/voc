#pragma once
#include "lib/workflows/assets/models/model_catalog.h"
#include "lib/workflows/enhancement/separation_job.h"
#include "lib/training/service/training_job.h"
#include "lib/tasks/tasks.h"
// 应用状态：配置 / 音色库 / 进程内推理 / 结果列表 / 日志。
// 只做数据与流程，不碰绘制；UI 层每帧读它、调它。
#include "lib/inference/service/rvc/realtime_host.h"
#include "lib/audio/playback/preview.h"
#include "lib/workflows/settings/config.h"
#include "lib/workflows/assets/voices/voice_library.h"
#include "tvlib/runner.h"
#include "gsv/runner.h"
#include "lib/workflows/workshop/voice_export/factory.h"
#include "lib/inference/service/rvc/rvc_runner.h"
#include "lib/training/service/rvc_train_runner.h"

#include <atomic>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace voc {

enum class Phase { Idle, Starting, Loading, Encoding, LoadingDit, Sampling, Decoding, Saving, Done, Failed, Cancelled };

const char* phase_title(Phase p);

struct LogLine {
	std::string text;
	int level = 0;   // 0 普通 1 阶段 2 步进 3 警告 4 错误 5 成功
	double at = 0.0;
};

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
	float shown = 0.0f;      // 动画进度 0..1（UI 平滑）
	bool ok = false;
	std::string error;
	std::string out_path;

	bool active() const {
		return phase != Phase::Idle && phase != Phase::Done && phase != Phase::Failed && phase != Phase::Cancelled;
	}
	double elapsed() const { return (ended_at > 0.0 ? ended_at : now_seconds()) - started_at; }
	static double now_seconds();
};

struct ResultItem {
	std::string path;
	std::string name;
	std::string module;   // 输出归属模块：longcat / gsv / rvc
	std::string format;   // 文件格式（WAV / FLAC / MP3 / M4A …）
	int sample_rate = 0;  // WAV 头可读；其它格式在预览解码后补（0 = 未知）
	int channels = 0;
	float seconds = 0.0f;
	std::uint64_t bytes = 0;
	std::int64_t write_time = 0;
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
	std::vector<vocsp::PartialCut> partial_cuts;   // 流式展示：本帧新到的区间

	bool active() const { return running; }
	float progress() const { return total > 0 ? static_cast<float>(done) / static_cast<float>(total) : 0.0f; }
};

// RVC 变声页的运行状态（与生成/工厂分开）
struct RvcState {
	bool running = false;
	std::string phase = "待命";   // 阶段文案（准备 / 加载模型 / 推理中 / 完成）
	float progress = 0.0f;        // 目标进度 0..1
	float shown = 0.0f;           // 动画进度（UI 平滑）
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

// RVC 模型工具（merge / extract-small）后台运行状态
struct RvcToolState {
	bool running = false;
	std::string phase = "待命";
	float progress = 0.0f;
	float shown = 0.0f;
	bool done = false;
	bool failed = false;
	std::string error;
	std::string out_path;
	std::string summary;          // 产物摘要（权重数/version/sr/f0）
	double elapsed_seconds = 0.0;
	std::deque<LogLine> lines;

	bool active() const { return running; }
};

// RVC 训练页状态（纯 C++ 训练链）
struct RvcTrainState {
	bool running = false;
	std::string phase = "待命";
	float progress = 0.0f;
	float shown = 0.0f;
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
	float shown = 0.0f;         // 动画进度（UI 平滑）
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
struct App {
	AppConfig cfg;
	VoiceLibrary library;
	tvlib::Runner runner;   // 推理在后台线程跑，事件排队回 UI 线程
	FactoryRunner factory_runner;
	FactoryState factory;
	// 语音切片（龙猫模块）：与音色工厂共用 vocsp 流水线，slice_only 模式只输出切片
	FactoryRunner slice_runner;
	FactoryState slice;
	std::string slice_input;    // 原始素材目录（每个角色一个子文件夹）
	std::string slice_output;   // 切片输出目录
	int craft_tab_request = -1;   // 音色工坊页签请求：0 语音切片 / 1 音色工厂
	int craft_tab_index = 0;      // 当前音色工坊页签
	std::string slice_workbench_status;   // 页面 10 工作台自己的状态出口（底部状态栏读取）
	bool slice_workbench_busy = false;
	float slice_workbench_progress = -1.0f;
	int slice_workbench_level = 0;        // 0 普通 / 1 成功 / 2 警告 / 3 错误
	RvcRunner rvc_runner;
	RvcState rvc;
	std::string rvc_input;   // RVC 页输入音频或目录（运行期状态，不持久化）
	std::vector<std::string> rvc_inputs;  // 从不同目录选取的批量文件
	// 批量转换选项（页面勾选框写入；仅运行期状态，不持久化）
	bool rvc_batch_recursive = false;
	bool rvc_batch_overwrite = true;
	// 模型工具（merge / extract-small）：后台线程 + 独立状态/日志
	RvcModelToolRunner rvc_tool_runner;
	RvcToolState rvc_tool;
	// RVC 音源分离（页面私有线程的只读镜像；底部状态栏显示用）
	SeparationJob rvc_separation;
	RvcTrainRunner rvc_train_runner;
	RvcTrainState rvc_train;
	// RVC 实时变声（WASAPI 设备链路 + RealtimeEngine；线程在 audio::RealtimeHost）
	audio::RealtimeHost realtime_host;
	RealtimeState realtime;
	gsv::Runner gsv_runner;   // GPT-SoVITS v5 后台引擎
	GsvState gsv;
	TrainingJob training_job;
	bool pending_gsv_autorun = false;   // 冒烟钩子：VOC_GSV_AUTORUN=N 自动连续生成 N 次
	int gsv_autorun_remaining = 0;
	// GPU 路径（gsv_gpu.dll 动态加载；CUDA 依赖不进主 exe）
	bool gsv_gpu_mode = false;
	void* gsv_gpu_handle = nullptr;
	std::thread gsv_gpu_thread;
	std::atomic<bool> gsv_gpu_finished{false};
	std::atomic<int> gsv_gpu_result{0};      // 0 成功 / 1 取消 / <0 失败
	std::atomic<int> gsv_gpu_stage{0};
	std::atomic<int> gsv_gpu_percent{0};
	std::atomic<int> gsv_gpu_chunk{0};
	std::atomic<int> gsv_gpu_chunks{0};
	std::atomic<std::uint64_t> gsv_gpu_pcm_samples{0};
	std::atomic<unsigned> gsv_gpu_pcm_blocks{0};
	std::atomic<int> gsv_gpu_cancel{0};
	std::mutex gsv_gpu_mutex;
	std::deque<LogLine> gsv_gpu_logs;
	std::string gsv_gpu_error;
	std::string gsv_gpu_out;
	double gsv_gpu_seconds = 0.0;
	RunState run;
	EngineState engine;              // 模型加载状态（与 run 分开）
	bool pending_autorun = false;    // 冒烟钩子：模型加载完成后自动生成一次
	bool pending_rvc_autorun = false;   // 冒烟钩子：VOC_RVC_AUTORUN=1 时自动跑一次 RVC 转换
	std::string pending_rvc_tool_autorun;   // 冒烟钩子：VOC_RVC_TOOL_AUTORUN=merge|extract（空 = 不跑）
	std::deque<RvcTrainStage> rvc_train_autorun_stages;  // VOC_TRAIN_AUTORUN 冒烟队列
	bool pending_realtime_autorun = false;     // 冒烟钩子：VOC_REALTIME_AUTORUN=1 时自动启动实时变声（GUI 接线验证）

	std::deque<LogLine> log_lines;
	int log_level_filter = -1;   // -1=全部 / 3=警告及以上 / 4=仅错误（运行日志页筛选）
	std::vector<ResultItem> results;

	std::string script;   // 台词唯一来源（编辑器 InputTextString 直接写回）

	std::string selected_voice;
	std::string selected_result;
	std::string status = "就绪";
	std::string out_name;

	AudioClip clip;
	Peaks clip_peaks;
	std::string clip_path;
	bool clip_playing = false;

	char search_buf[128] = {};
	int char_filter = -1;

	float voice_scroll = 0.0f;    // 音色列表滚动位置
	float result_scroll = 0.0f;   // 结果列表滚动位置

	int page = 0;
	// —— 侧栏按模块导航：请求由侧栏写入，页面消费后清空；索引字段供侧栏高亮 ——
	int gsv_view_request = -1;   // 0=语音合成 1=数据工具 2=微调训练
	int gsv_view_index = 0;
	int rvc_tab_request = -1;    // 0=转换 1=模型工具 2=音源分离 3=常见问题
	int rvc_tab_index = 0;
	std::string results_filter;  // 输出页过滤：""=全部 / longcat / gsv / rvc
	bool auto_scroll_log = true;
	bool show_help = false;
	bool dirty_settings = false;

	// —— 生命周期 ——
	void init();
	void poll();
	void shutdown();
	void save_settings();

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
	bool start_slicing();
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
	bool rvc_tool_busy() const { return rvc_tool_runner.busy(); }
	bool start_rvc_model_tool(RvcModelToolOptions options);
	void cancel_rvc_model_tool();
	void poll_rvc_model_tool();

	// —— GPT-SoVITS 语音合成 ——
	struct GpuSupport { bool infer = false, train = false; std::string error; };
    std::optional<GpuSupport> gsv_support;
    void probe_gsv_device();
    bool gsv_models_ready() const;      // 模型目录文件齐全
	bool gsv_can_run() const;
	bool start_gsv();                   // 加载/编码参考音/生成 自动串接
	void request_gsv_weight_reload();
	// 输出格式编码器探测（与 rvc_cli --probe-formats 同一实现；结果写日志+toast）
	void probe_rvc_output_formats();
	void cancel_gsv();
	void poll_gsv();
	bool start_gsv_gpu();
	bool start_gsv_cpu();
	void poll_gsv_gpu();
	void stop_gsv_gpu();
	gsv::Request make_gsv_request() const;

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
	bool catalog_ready() const { return !initial_voice_scan_ && !initial_result_scan_ && !scanning_models_; }
	void import_script(const std::string& path);
	void rescan_library();
	void rescan_results();
	void select_voice(const std::string& dir);
	void select_result(const std::string& path);
	void load_clip(const std::string& path);   // 加载参考/结果波形（WAV 直读，非 WAV 走 Media Foundation）
	// 试听当前选中的生成结果：WAV 直接播；其它格式先解码成 24k WAV 临时文件再播
	bool start_result_playback(std::string& error);
	void set_status(std::string text);
	void toast(std::string text);          // 状态栏 + 日志（轻提示由 UI 层显示）
	void log_ui(std::string text, int level = 0);   // UI 错误写运行日志（不弹 toast）
	std::string take_toast();              // 取出待显示提示（UI 层消费一次）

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

private:
	tasks::Latest<std::expected<RvcModelSpeakerInfo, std::string>> rvc_speakers_task_;
	void apply_loaded(bool ok, bool cancelled, const std::string& error);
	void flush_invalidate();
	void poll_models();
    void apply_startup_test_options();
    void poll_test_requests();
    void poll_assets();
    struct ScriptImport { std::string filename, original, text; };
    tasks::Latest<ScriptImport> script_job_;
    tasks::Latest<VoiceLibrary> voice_job_;
    tasks::Latest<std::vector<ResultItem>> result_job_;
    tasks::Latest<audio::Preview> wave_job_;
    std::shared_ptr<audio::PreviewFile> preview_file_;
    std::string wave_path_;
    bool wave_loading_ = false, play_when_loaded_ = false;
    bool initial_voice_scan_ = true, initial_result_scan_ = true;
    tasks::Latest<ModelCatalog> model_job_;
    std::string model_key_;
    bool scanning_models_ = false;
    double next_model_scan_ = 0.0;

	gsv::Request gsv_req_;     // 本次任务参数（load → prepare → start 复用）
	bool gsv_fragment_ = false;   // 本次生成是否走 return_fragment（分段返回）路径
	bool gsv_start_generate();     // 按当前 cfg 选择普通 / 分段返回启动后台生成
	gsv::WeightSources gsv_weights_;
	int gsv_stage_ = 0;        // 0=load, 1=prepare_reference, 2=generate
	tasks::Latest<GpuSupport> gpu_probe_;
    bool probing_gpu_ = false, waiting_gsv_start_ = false;
    bool gsv_weight_reload_pending_ = false;
    struct GsvFrontendResult {
        std::string models, warning;
        bool preload = false;
    };
    tasks::Latest<GsvFrontendResult> gsv_frontend_job_;
    bool preparing_gsv_frontend_ = false;
    void prepare_gsv_frontend(bool preload);
    bool start_prepared_gsv();
	bool gsv_preloading_ = false;
	void preload_gsv_weights();
	void finish_gsv_preload();
	// 已加载/已编码状态的签名：连续生成时跳过重复 load / prepare
	std::string gsv_active_models_;
	gsv::WeightSources gsv_active_weights_;
	int gsv_active_device_ = -1;
	std::string gsv_active_ref_sig_;

	tasks::Latest<bool> realtime_command_;
    bool starting_realtime_ = false;
    bool stopping_realtime_ = false;
    bool realtime_failure_logged_ = false;
	bool invalidate_pending_ = false;
	std::string invalidate_reason_;

	void apply_event(const tvlib::Event& event);
	void apply_stage(tvlib::Stage stage);
	void finish_run(bool ok, bool cancelled, const std::string& error);
	void append_log(std::string text, int level);
	// task-22：审计行（level 3，带 [audit] 前缀；append_audit_once 每会话同 key 只写一次）
	void append_audit(std::string text);
	void append_audit_once(const std::string& key, std::string text);
	std::vector<std::string> audit_keys_;
	std::string pending_toast_;
};

} // namespace voc
