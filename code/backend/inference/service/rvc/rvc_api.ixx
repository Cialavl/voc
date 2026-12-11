export module voc.inference.service.rvc;
import std;

export extern "C++" {

namespace voc {

struct RvcOptions {
	std::string input_wav;
	std::string output_wav;
	std::string rvc_root;     // 含 assets/hubert_base、assets/rmvpe
	std::string model_path;   // RVC .pth
	std::string index_path;   // 可空：空 = 按官方 get_index_path_from_model 规则自动匹配
	int pitch = 0;            // 半音
	// 索引检索比例，官方 WebUI 单次推理默认 0.75（webui.py:1916-1922）；0 = 不检索。
	float index_rate = 0.75F;
	float protect = 0.33F;
	float rms_mix = 1.0F;
	int resample_sr = 0;      // 0 = 不重采样
	int sid = 0;              // 说话人 id
	std::string f0_method = "rmvpe";   // f0 提取方法："rmvpe"（默认）/ "pm"（Praat AC 移植）
	// 输出格式（默认 0 = WAV 16-bit，与旧行为一致）：
	//   0=WAV 16-bit / 1=WAV 24-bit / 2=WAV 32-bit float / 3=FLAC / 4=MP3 / 5=M4A
	// 非 WAV 走 Media Foundation（系统缺编码器时给出可读错误）；mp3/m4a 用 bitrate_kbps。
	int output_format = 0;
	int bitrate_kbps = 192;            // MP3/M4A 码率（32-512 kbps）
	bool use_cuda = false;
	bool automatic_device = false;
	bool use_directml = false;
	int device_index = 0;            // CUDA 卡号（torch::Device(torch::kCUDA, device_index)）
	// 半精度推理：仅 CUDA 生效（CPU 不支持 fp16）；CUDA 分配探测失败回退 CPU 时强制 fp32。
	bool use_fp16 = false;           // 旧语义（保留兼容）：true = 强制 fp16（等价 fp16_mode="on"）
	// fp16 三态（对齐官方 configs/config.py:21-44::get_device_dtype_sm）：
	//   "auto"（默认）= 按 GPU 规则自动判定（sm>6.1 且显存+0.4>=4GiB → fp16；sm==6.1/GTX16 系 → fp32；
	//                    CPU 恒 fp32）；"on" = 强制 fp16；"off" = 强制 fp32。
	//   空串 = 只按旧 bool use_fp16 / 进程偏好决定（旧调用方语义）。旧调用方把 use_fp16 设 true 仍视为 on。
	std::string fp16_mode = "auto";
	// 显式切段分档覆盖：-1 = 自动（按精度/显存档位）；>=1 时在自动档位之后逐项覆盖。
	int x_pad = -1;
	int x_query = -1;
	int x_center = -1;
	int x_max = -1;
	// —— 目录批处理（task-32）：input_wav 为目录时生效。
	bool batch = false;         // 强制按批量模式（否则由 input 是否为目录自动判断）
	bool recursive = false;     // 递归子目录（输出保留相对子目录结构）
	bool overwrite = true;      // 桌面批量默认覆盖同名产物
	std::string output_dir;     // 批处理输出目录（自动创建；为空则报错）
	// >=0：每个文件推理前 torch::manual_seed（与 CLI --seed 一致，批量/单文件结果可逐字节对拍）
	std::int64_t seed = -1;
	std::vector<std::string> input_files;
};

struct RvcLogLine {
	std::string text;
	int level = 0;   // 与日志页一致：0 普通 1 阶段 3 警告 4 错误 5 成功
};

struct RvcProgress {
	float fraction = 0.0F;
	std::string stage;
};

struct RvcOutcome {
	bool ok = false;
	bool cancelled = false;
	std::string error;
	std::string out_path;            // 单文件产物 / 批量时第一个产物
	float audio_seconds = 0.0F;      // 单文件：输出音频时长；批量：所有产物时长之和
	double elapsed_seconds = 0.0;
	// —— 批量结果（单文件模式下 batch_total=1）——
	bool batch = false;
	int batch_total = 0;
	int batch_ok = 0;
	int batch_skipped = 0;
	int batch_failed = 0;
	std::vector<std::string> out_paths;    // 全部产物（成功写出的）
	std::vector<std::string> failures;     // "<输入文件>：<错误>"
};

} // namespace voc

namespace voc {

struct RvcConversionEvents {
    std::function<void(const std::string&, int)> log;
    std::function<void(float, const std::string&)> progress;
    std::function<bool()> cancelled;
};

struct RvcConversionSession {
    RvcConversionSession();
    ~RvcConversionSession();
    RvcOutcome run(RvcOptions options, const RvcConversionEvents& events);
    void clear();

private:
    struct Cache;
    std::unique_ptr<Cache> cache_;
};

} // namespace voc

// 实时变声主机：设备链路 + RVC 实时引擎 + TorchGate 降噪 + 统计/自测。
//
// 对齐官方 realtime_gui.py：
//   GUIConfig（46-65）        → RealtimeHostConfig 的默认值；
//   start_vc()/start_stream() → RealtimeHost::start()（加载模型 → 打开 WASAPI 双工流 → 预热门限）；
//   audio_callback()          → worker 线程（read_block → 降噪 → engine.process → 降噪 → write_block）；
//   I_noise_reduce/O_noise_reduce（806-850）→ input_denoise/output_denoise（TorchGate）；
//   function = im / vc（519-520）→ mode（0 = 输出变声 / 1 = 输入监听）；
//   delay_time / infer_time（407-410,474-485）→ algo_latency_ms / last_infer_ms。
//
// 线程模型：start() 起一条 worker 线程（加载模型 + 运行推理循环 + 收集统计），
// stop() 请求停止并 join；音频层的采集/播放线程在 DuplexAudioStream 内部。
// 实时参数（pitch/formant/index_rate/rms_mix/threshold/f0/降噪开关/模式）可热更新
// （update_live），块长/交叉淡化/额外推理时长需重启（与官方「其它参数不支持热更新」一致）。

namespace voc::audio {

/// 已实现的 Windows hostapi 下拉。
std::vector<std::string> realtime_host_api_names();

struct RealtimeDeviceEntry {
    std::string id;                 // WASAPI endpoint id
    std::string name;               // 友好名（UTF-8）
    bool is_default = false;
    int default_sample_rate = 0;
    int channels = 0;
};

struct RealtimeDeviceList {
    std::vector<RealtimeDeviceEntry> inputs;
    std::vector<RealtimeDeviceEntry> outputs;
    std::string default_input_name;
    std::string default_output_name;
    std::string error;
};

/// 枚举实时页的设备列表（WASAPI；失败/无设备时 error 给出可读原因）。
RealtimeDeviceList enumerate_realtime_devices(std::string_view host_api = "WASAPI");

/// 实时页启动参数（从 AppConfig + 页面状态构建，见 page_realtime / run_realtime_selftest）。
struct RealtimeHostConfig {
    std::string rvc_root;
    std::string model_path;
    std::string index_path;          // 空 = 按官方规则自动匹配 added 索引
    std::string input_device;        // 设备名或 endpoint id（空 = 默认录音设备）
    std::string output_device;       // 设备名或 endpoint id（空 = 默认播放设备）
    std::string host_api = "WASAPI";
    bool wasapi_exclusive = false;
    bool use_model_sample_rate = true;   // true = sr_model；false = sr_device
    int pitch = 0;
    float formant = 0.0F;
    float index_rate = 0.0F;
    float rms_mix = 0.0F;
    float threshold = -60.0F;
    int f0_method = 0;               // 0 = rmvpe / 1 = pm / 2 = fcpe（与 AppConfig.rvc_f0_method 同语义）
    double block_ms = 250.0;
    double crossfade_ms = 50.0;
    double extra_ms = 2500.0;
    bool input_denoise = false;
    bool output_denoise = false;
    int mode = 0;                    // 0 = 输出变声（vc）/ 1 = 输入监听（im）
    bool use_cuda = false;
    bool use_directml_features = false;
    int device_index = 0;            // CUDA 或 DirectML 编号
    std::string fp16_mode = "auto";  // auto/on/off（官方 get_device_dtype_sm 规则）
    bool use_cuda_graphs = true;     // 实时 net_g / HuBERT CUDA Graph（官方 realtime 默认开）
    std::string capture_wet;         // 非空 = 把播放的湿声累计写成 WAV（自测）
    std::string capture_dry;         // 非空 = 把采集的原始声累计写成 WAV（自测 A/B）
};

/// 可热更新的实时参数（官方事件循环里的 hot update 参数）。
struct RealtimeLiveParams {
    int pitch = 0;
    float formant = 0.0F;
    float index_rate = 0.0F;
    float rms_mix = 0.0F;
    float threshold = -60.0F;
    int f0_method = 0;
    bool input_denoise = false;
    bool output_denoise = false;
    int mode = 0;
};

struct RealtimeHostStats {
    bool loading = false;        // 加载模型 / 打开设备中
    bool ready = false;          // 双工流运行中
    bool failed = false;
    std::string status;          // 当前阶段文案
    std::string error;           // 失败原因（可读中文）
    std::string input_device;
    std::string output_device;
    std::string device_label;    // 例："CUDA:0 fp16 (auto) + CUDA Graph"
    std::string f0_name;         // "rmvpe" / "pm" / "fcpe"
    std::string mode_name;       // "输出变声" / "输入监听"
    std::string index_path;      // 实际加载的索引（空 = 无）
    int sample_rate = 0;
    int block_frames = 0;
    int buffer_frames = 0;
    int capture_bytes = 4;   // 4 = float32 / 2 = 独占 PCM16 回退
    int render_bytes = 4;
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
};

struct RealtimeSession;

struct RealtimeHost {
    RealtimeHost();
    ~RealtimeHost();
    RealtimeHost(const RealtimeHost&) = delete;
    RealtimeHost& operator=(const RealtimeHost&) = delete;

    /// 异步启动（加载模型 / 打开设备 / 进入推理循环）；失败原因稍后经 stats().error 读取。
    /// 已启动时返回 false。
    bool start(const RealtimeHostConfig& config);
    /// 请求停止并 join（幂等；可重复调用）。
    void stop();
    bool busy() const;
    void update_live(const RealtimeLiveParams& params);
    RealtimeHostStats stats() const;
    /// 当前是否由 rvc_realtime_gpu.dll 提供实时宿主（false = 主程序 CPU 宿主）。
    bool using_gpu_backend() const;

 private:
    struct GpuBackend;
    std::unique_ptr<RealtimeSession> impl_;
    std::unique_ptr<GpuBackend> gpu_;
    std::optional<RealtimeHostStats> completed_gpu_stats_;
};

} // namespace voc::audio

namespace voc::audio {

int run_realtime_selftest(const RealtimeHostConfig& config, const std::string& workspace);
int run_realtime_device_check(const RealtimeHostConfig& config, const std::string& log_prefix, int seconds);

} // namespace voc::audio

namespace voc::audio {

struct RealtimeSession {
    RealtimeSession();
    ~RealtimeSession();

    bool start(const RealtimeHostConfig& config);
    void stop();
    bool busy() const;
    void update_live(const RealtimeLiveParams& params);
    RealtimeHostStats stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace voc::audio

// RVC 离线转换后台运行器：把 rvc 引擎（模型加载 + 变声推理）放到工作线程，
// 事件排队回 UI 线程（与 tvlib::Runner / FactoryRunner 同一套模式）。
//
// 线程模型：
//   start()  → 起线程，run() 内做（模型缓存命中则跳过加载）→ 读输入音频
//            （WAV 内置读取；flac/mp3/m4a/aac/wma 等走 Media Foundation）→ 重采样到 16k
//            → OfflinePipeline::process() → 写 WAV；
//   cancel() → std::stop_token，在阶段之间生效（推理过程中不可中断，属 rvc 库限制）；
//   UI 线程每帧 drain_lines() / take_progress() / take_outcome()。
//
// 模型缓存：同一个 RvcRunner 复用已加载的 HuBERT / RMVPE / net_g（冷启动约 1~3 s，
// 之后换音频只需重新推理）；root / model / index / device / 精度任一变化才重新加载。

namespace voc {

// ============================================================================
// 多说话人 / 模型元数据
// ============================================================================

/// speaker_info 里的一项（已按官方 normalized_speaker_info 过滤、按 id 升序）。
struct RvcSpeakerEntry {
	int id = 0;
	std::string name;
};

struct RvcModelSpeakerInfo {
	int speaker_count = 0;                  // 模型 n_spk（emb_g 行数；缺失时退回 config 的 spk_embed_dim）
	std::vector<RvcSpeakerEntry> speakers;  // speaker_info 规范化结果（空 = 模型没有声明）
};

/// 只读 .pth 元数据（load_checkpoint + speaker_count/parse_speaker_info），不加载模型权重。
/// 供 UI 决定说话人下拉/滑条范围；读取失败返回错误文本。
std::expected<RvcModelSpeakerInfo, std::string> inspect_rvc_model_speakers(const std::string& model_path);

/// 进程级 fp16 偏好镜像（持久化配置在 AppConfig::rvc_use_fp16，页面切换时同步到这里）。
/// 实际是否用 fp16 由 RvcRunner::run 决定：只有 CUDA 真正可用时才启用，否则回退 fp32。
void set_rvc_fp16_preference(bool enabled);
bool rvc_fp16_preference();

struct RvcConversionSession;

struct RvcRunner {
	RvcRunner();
	~RvcRunner();
	RvcRunner(const RvcRunner&) = delete;
	RvcRunner& operator=(const RvcRunner&) = delete;

	bool start(RvcOptions options);
	void cancel();
	bool unload_model();
	bool running() const { return running_.load(std::memory_order_acquire); }
	bool busy() const { return running_.load(std::memory_order_acquire) || thread_.joinable(); }

	std::vector<RvcLogLine> drain_lines();
	bool take_progress(RvcProgress& out);   // 有新进度时返回 true
	bool take_outcome(RvcOutcome& out);     // 完成时取一次

private:
	void run(RvcOptions options, std::stop_token token);
	void push_line(std::string text, int level);
	void push_progress(float fraction, std::string stage);

	std::thread thread_;
	std::stop_source stop_;
	std::atomic<bool> running_{false};
	mutable std::mutex mutex_;
	std::vector<RvcLogLine> lines_;
	RvcProgress progress_;
	bool has_progress_ = false;
	RvcOutcome outcome_;
	bool has_outcome_ = false;
	std::unique_ptr<RvcConversionSession> session_;
};

// ============================================================================
// 模型工具（merge / extract-small）：后台线程 + 进度/日志，产物与 CLI 完全一致
// 通过 backend/inference/models/rvc/common 的模型工具接口处理检查点。
// ============================================================================

enum class RvcModelToolKind {
	Merge,          // 官方模型融合：alpha × A + (1-alpha) × B
	ExtractSmall,   // 官方提取小模型：去 enc_q、half、按官方 config 重写
	ShowInfo,
	ChangeInfo,
};

const char* model_tool_name(RvcModelToolKind kind);

struct RvcModelToolOptions {
	RvcModelToolKind kind = RvcModelToolKind::Merge;
	std::string model_a;          // merge：A；extract：源模型
	std::string model_b;          // merge：B（必填）
	std::string output;           // 输出 .pth
	std::string info;             // change-info 写入的说明
	double alpha = 0.5;           // merge 插值比例（0..1）
	std::string version;          // "" = 自动；"v1"/"v2"（merge/extract 通用）
	std::string sr;               // "" = 自动；"32k"/"40k"/"48k"（extract 用）
	int f0 = -1;                  // -1 = 自动；0/1（extract 用）
	bool half = true;             // extract-small 权重 fp16（官方固定 half；false = --no-half 调试）
	bool force = false;           // 输出已存在时是否覆盖（默认拒绝，与 CLI 一致）
};

struct RvcModelToolOutcome {
	bool ok = false;
	bool cancelled = false;
	std::string error;
	std::string out_path;
	double elapsed_seconds = 0.0;
	std::string summary;          // 模型摘要（version/sr/f0/speaker 数等，供 UI/日志展示）
};

class RvcModelToolRunner {
public:
	RvcModelToolRunner() = default;
	~RvcModelToolRunner();
	RvcModelToolRunner(const RvcModelToolRunner&) = delete;
	RvcModelToolRunner& operator=(const RvcModelToolRunner&) = delete;

	bool start(RvcModelToolOptions options);
	void cancel();
	bool running() const { return running_.load(std::memory_order_acquire); }
	bool busy() const { return running_.load(std::memory_order_acquire) || thread_.joinable(); }

	std::vector<RvcLogLine> drain_lines();
	bool take_progress(RvcProgress& out);
	bool take_outcome(RvcModelToolOutcome& out);

private:
	void run(RvcModelToolOptions options, std::stop_token token);
	void push_line(std::string text, int level);
	void push_progress(float fraction, std::string stage);

	std::thread thread_;
	std::stop_source stop_;
	std::atomic<bool> running_{false};
	mutable std::mutex mutex_;
	std::vector<RvcLogLine> lines_;
	RvcProgress progress_;
	bool has_progress_ = false;
	RvcModelToolOutcome outcome_;
	bool has_outcome_ = false;
};

} // namespace voc

namespace voc {

enum class SeparationFormat { Wav, Flac, Mp3, M4a };
enum class SeparationDevice { Cpu, Cuda, DirectMl };

struct SeparationRequest {
    std::string input, primary, secondary, models, weights, config, preset_id;
    std::vector<std::string> inputs;
    SeparationDevice device = SeparationDevice::Cpu;
    int device_index = 0;
    SeparationFormat format = SeparationFormat::Wav;
    int bitrate = 320;
};

struct SeparationPreset {
    std::string_view id, model_type;
};

struct SeparationProgress {
    std::size_t processed, total;
    std::string message;
    bool error;
    float file_fraction;
};

struct SeparationResult {
    std::size_t total, completed, failed;
    bool cancelled;
};

} // namespace voc

}
