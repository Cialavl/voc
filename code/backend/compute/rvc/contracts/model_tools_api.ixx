export module voc.inference.service.rvc.model_tools;
import std;
import voc.inference.service.rvc;

export extern "C++" {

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

// ============================================================================
// 模型工具（merge / extract-small）：后台线程 + 进度/日志，产物与 CLI 完全一致
// 通过 backend/models/torch/rvc/common 的模型工具接口处理检查点。
// 与推理服务分开：本模块只使用 voc.inference.service.rvc 的日志/进度 DTO。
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
	using Options = RvcModelToolOptions;
	using Outcome = RvcModelToolOutcome;
	using Progress = RvcProgress;
	using LogEntry = RvcLogLine;
	static const char* tool_name(RvcModelToolKind kind) { return model_tool_name(kind); }

	RvcModelToolRunner();
	~RvcModelToolRunner();
	RvcModelToolRunner(const RvcModelToolRunner&) = delete;
	RvcModelToolRunner& operator=(const RvcModelToolRunner&) = delete;

	void set_completion_signal(std::move_only_function<void() noexcept> signal);
	bool start(RvcModelToolOptions options);
	void cancel();
	bool running() const;
	bool busy() const;

	std::vector<RvcLogLine> drain_lines();
	bool take_progress(RvcProgress& out);
	bool take_outcome(RvcModelToolOutcome& out);

private:
	struct Impl;
	std::unique_ptr<Impl> impl_;
};

} // namespace voc

}
