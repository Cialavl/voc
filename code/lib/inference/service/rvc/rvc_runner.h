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
#include "lib/inference/service/rvc/conversion_types.h"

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
