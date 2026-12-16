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
	bool use_cuda = false;           // 显式 CUDA 请求（automatic_device=false 时）：入口缺失/不可用报错，不降级
	bool automatic_device = false;   // 自动设备：优先 GPU 插件/内置 CUDA→DirectML→CPU；只有自动模式允许回退
	bool use_directml = false;       // 显式 DirectML（离线）；失败报错不降级
	int device_index = 0;            // CUDA 卡号（0 起）
	// 半精度推理：仅 CUDA 生效（CPU 不支持 fp16）；CUDA 分配探测失败回退 CPU 时强制 fp32。
	bool use_fp16 = false;           // 旧语义（保留兼容）：true = 强制 fp16（等价 fp16_mode="on"）
	// fp16 三态（对齐官方 configs/config.py:21-44::get_device_dtype_sm）：
	//   "auto"（默认）= 按 GPU 规则自动判定（sm>6.1 且显存+0.4>=4GiB → fp16；sm==6.1/GTX16 系 → fp32；
	//                    CPU 恒 fp32）；"on" = 强制 fp16；"off" = 强制 fp32。
	//   空串 = 只按旧 bool use_fp16 决定（true → on，false → off，旧调用方语义）。旧调用方把 use_fp16 设 true 仍视为 on。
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
	// >=0：每个文件推理前重置推理后端随机数生成器（与 CLI --seed 一致，批量/单文件结果可逐字节对拍）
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
	// 实际执行设备：cpu / cuda:N / directml:N。只在真实成功或批量有实际完成文件时填写；
	// 批量部分失败或取消时保留已完成项的设备。没有成功项时保持为空。
	std::string device;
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

// ============================================================================
// RVC 实际设备回报纯规则（不依赖 Torch / GPU / 插件，可在无 GPU 环境测试）
// ============================================================================

enum class RvcExecutionBackend { Cpu, Cuda, DirectMl };

struct RvcExecutionDevice {
	RvcExecutionBackend backend = RvcExecutionBackend::Cpu;
	int index = 0;

	std::string token() const {
		switch (backend) {
		case RvcExecutionBackend::Cuda: return "cuda:" + std::to_string(index);
		case RvcExecutionBackend::DirectMl: return "directml:" + std::to_string(index);
		case RvcExecutionBackend::Cpu: break;
		}
		return "cpu";
	}
};

/// 解析实际设备标识：只接受 "cpu"、"cuda:<非负整数>"、"directml:<非负整数>"。
/// "cuda:plugin" 等旧占位/未知格式返回 nullopt；前导零会被规范化为十进制编号。
inline std::optional<RvcExecutionDevice> parse_rvc_execution_device(std::string_view text) {
	if (text == "cpu") return RvcExecutionDevice{RvcExecutionBackend::Cpu, 0};
	const auto parse_indexed = [&](std::string_view prefix,
								   RvcExecutionBackend backend) -> std::optional<RvcExecutionDevice> {
		if (!text.starts_with(prefix)) return std::nullopt;
		const std::string_view digits = text.substr(prefix.size());
		if (digits.empty() || digits.size() > 9) return std::nullopt;
		int value = 0;
		for (const char ch : digits) {
			if (ch < '0' || ch > '9') return std::nullopt;
			value = value * 10 + (ch - '0');
		}
		return RvcExecutionDevice{backend, value};
	};
	if (auto device = parse_indexed("cuda:", RvcExecutionBackend::Cuda)) return device;
	if (auto device = parse_indexed("directml:", RvcExecutionBackend::DirectMl)) return device;
	return std::nullopt;
}

/// RvcOutcome 是否允许填写实际设备：单文件必须真实成功；批量必须至少有一个文件真实完成。
/// 批量取消也按成功项数判断。全部跳过、全部失败、单文件失败或取消时不沿用缓存设备。
inline bool rvc_should_report_actual_device(bool ok, bool batch, int batch_ok) noexcept {
	return batch ? batch_ok > 0 : ok;
}

/// 计算 RvcOutcome.device：仅当本次运行真实完成且实际设备已知时返回规范标识，否则返回空串。
inline std::string rvc_outcome_device_token(bool ok, bool batch, int batch_ok,
											bool actual_device_known,
											const RvcExecutionDevice& actual) {
	if (!actual_device_known || !rvc_should_report_actual_device(ok, batch, batch_ok)) return {};
	return actual.token();
}

struct RvcPluginDeviceResult {
	// true = 插件返回成功且结果可信，可用于完成 RvcOutcome。device 仍可为空：
	// 批量全部跳过没有实际执行，不得伪造设备。
	bool accepted = false;
	std::string device;
	std::string error;
};

/// 校验 GPU 插件设备。plugin_ok 表示整体成功或批量有成功项，仅用于设备判定：
///   - 没有成功项且插件失败（plugin_ok=false）：不接受、不回报设备（即使缓冲区残留旧值也不得沿用）；
///   - 插件成功且回报合法实际设备（cpu / cuda:N / directml:N）：接受并规范化该设备；
///   - 插件成功但回报为空：接受成功、设备保持为空（仅合法来源是批量全部跳过/无实际执行）；
///   - 插件成功但回报非法（包括旧占位 "cuda:plugin"）：按失败处理，不猜测设备。
inline RvcPluginDeviceResult rvc_plugin_device_result(bool plugin_ok,
													  std::string_view reported_device) {
	RvcPluginDeviceResult result;
	if (!plugin_ok) return result;
	if (reported_device.empty()) {
		result.accepted = true;
		return result;
	}
	const auto parsed = parse_rvc_execution_device(reported_device);
	if (!parsed) {
		result.error = "RVC GPU 插件回报的实际执行设备无效：" + std::string(reported_device);
		return result;
	}
	result.accepted = true;
	result.device = parsed->token();
	return result;
}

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

// 实时宿主设备策略（纯规则，无 GPU 可测）：
//   Cpu  = 只允许内置实时会话以 CPU 运行（use_cuda=false、automatic_device=false）；
//   Cuda = 显式 CUDA（use_cuda=true、automatic_device=false）：GPU 插件缺失/启动失败、
//          内置实现 CUDA 不可用或精度决策不可用都必须报错，绝不回退 CPU；
//   Auto = 自动设备（automatic_device=true，兼容旧调用方同时置 use_cuda=true）：
//          优先 GPU 插件，其次内置 CUDA，只有该策略允许不可用时回退 CPU。
// use_directml_features 是独立于 CUDA 的既有 DirectML 特性路径：CPU 主策略下由内置宿主加载
// DirectML 特性后端（不尝试 GPU 插件、不尝试 CUDA）；自动模式不会隐式打开它。
enum class RvcRealtimeDevicePolicy { Auto, Cpu, Cuda };

inline RvcRealtimeDevicePolicy resolve_realtime_device_policy(bool use_cuda, bool automatic_device,
                                                               bool use_directml_features = false) noexcept {
    (void)use_directml_features;   // DirectML 特性开关不改变 CUDA 策略，见上。
    if (automatic_device) return RvcRealtimeDevicePolicy::Auto;
    if (use_cuda) return RvcRealtimeDevicePolicy::Cuda;
    return RvcRealtimeDevicePolicy::Cpu;
}

inline bool rvc_realtime_policy_uses_gpu_plugin(RvcRealtimeDevicePolicy policy) noexcept {
    return policy == RvcRealtimeDevicePolicy::Auto || policy == RvcRealtimeDevicePolicy::Cuda;
}

/// 显式 CUDA 策略要求真正拿到 CUDA 执行；Auto 不要求（允许回退）；CPU 不尝试 CUDA。
inline bool rvc_realtime_policy_requires_cuda(RvcRealtimeDevicePolicy policy) noexcept {
    return policy == RvcRealtimeDevicePolicy::Cuda;
}

inline bool rvc_realtime_policy_allows_cpu_fallback(RvcRealtimeDevicePolicy policy) noexcept {
    return policy == RvcRealtimeDevicePolicy::Auto;
}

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
    bool use_cuda = false;           // 旧字段：true 且 automatic_device=false = 显式 CUDA（禁止回退）
    bool automatic_device = false;   // 自动设备：优先 GPU 插件/内置 CUDA，仅不可用时回退 CPU
    // DirectML 特性路径（既有语义）：主网络保持 CPU，仅特性/声码器走 DirectML；只在 Cpu 策略下启用。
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
    /// 显式 CUDA 的 GPU 插件缺失/启动失败会同步返回 false，并把具体原因写入 stats().error；
    /// 已启动时返回 false。
    bool start(const RealtimeHostConfig& config);
    /// 请求停止并 join（幂等；可重复调用）。
    void stop();
    bool busy() const;
    void update_live(const RealtimeLiveParams& params);
    RealtimeHostStats stats() const;
    /// 当前是否由 voc_torch_gpu.dll 提供实时宿主（false = 主程序 CPU 宿主）。
    bool using_gpu_backend() const;

 private:
    struct GpuBackend;
    std::unique_ptr<RealtimeSession> impl_;
    std::unique_ptr<GpuBackend> gpu_;
    std::optional<RealtimeHostStats> completed_gpu_stats_;
    std::optional<RealtimeHostStats> failed_stats_;   // start() 同步失败的具体原因（stats() 回传）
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

// RVC 离线转换后台运行器：把 rvc 引擎（模型加载 + 变声推理）放到后台任务，
// 事件排队回 UI 线程。线程/单活动槽/按代取消/终态与析构汇合由 tasks::Job 统一提供；
// 这里只保留 RVC 领域日志、最新进度与可消费一次的 RvcOutcome。
//
// 语义：
//   start()  → 启动一次转换（模型缓存命中则跳过加载）→ 读输入音频
//            （WAV 内置读取；flac/mp3/m4a/aac/wma 等走 FFmpeg）→ 重采样到 16k
//            → OfflinePipeline::process() → 写输出；
//   cancel() → 按代停止令牌，在阶段之间生效（推理过程中不可中断，属 rvc 库限制）；
//   UI 线程每帧 drain_lines() / take_progress() / take_outcome()。
//   running() 在整个转换期间为 true；busy() 额外覆盖终态已发布但尚未被
//   take_outcome() 取走的活动槽（与旧实现线程 join 前的可见性一致）。
//
// 模型缓存：同一个 RvcRunner 复用已加载的 HuBERT / RMVPE / net_g（冷启动约 1~3 s，
// 之后换音频只需重新推理）；root / model / index / device / 精度任一变化才重新加载。

namespace voc {

struct RvcConversionSession;

struct RvcRunner {
	RvcRunner();
	~RvcRunner();
    void set_completion_signal(std::move_only_function<void() noexcept> signal);
	RvcRunner(const RvcRunner&) = delete;
	RvcRunner& operator=(const RvcRunner&) = delete;

	bool start(RvcOptions options);
	void cancel();
	bool unload_model();
	bool running() const;
	bool busy() const;

	std::vector<RvcLogLine> drain_lines();
	bool take_progress(RvcProgress& out);   // 有新进度时返回 true
	bool take_outcome(RvcOutcome& out);     // 完成时取一次

private:
	struct Impl;
	std::unique_ptr<Impl> impl_;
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
