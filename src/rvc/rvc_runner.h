#pragma once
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
#include <atomic>
#include <expected>
#include <memory>
#include <mutex>
#include <stop_token>
#include <string>
#include <thread>
#include <vector>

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
	// —— 目录批处理（task-32）：input_wav 为目录时生效，语义对齐 CLI 的
	//    `rvc_cli convert --input <dir> --out-dir <dir> --recursive --overwrite` ——
	bool batch = false;         // 强制按批量模式（否则由 input 是否为目录自动判断）
	bool recursive = false;     // 递归子目录（输出保留相对子目录结构）
	bool overwrite = true;      // 桌面批量默认覆盖同名产物
	std::string output_dir;     // 批处理输出目录（自动创建；为空则报错）
	// >=0：每个文件推理前 torch::manual_seed（与 CLI --seed 一致，批量/单文件结果可逐字节对拍）
	int64_t seed = -1;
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

class RvcRunner {
public:
	RvcRunner();   // 定义在 .cpp（Cache 是不完整类型，避免默认构造在未包含实现的 TU 里实例化清理路径）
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
	struct Cache;   // 已加载模型（仅在运行线程访问）

	void run(RvcOptions options, std::stop_token token);
	void release_cached_model();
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
	std::unique_ptr<Cache> cache_;
};

// ============================================================================
// 模型工具（merge / extract-small）：后台线程 + 进度/日志，产物与 CLI 完全一致
// 通过 lib/rvc 的模型工具接口处理检查点。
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
