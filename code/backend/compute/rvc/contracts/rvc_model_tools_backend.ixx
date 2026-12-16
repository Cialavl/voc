export module voc.rvc.model_tools.backend;
import std;

// RVC 模型工具后端端口（项目自有 DTO，无 Torch/第三方类型）。
//
// 服务层只构造 ToolRequest 并消费纯结果；检查点读写、权重融合/提取、说明修改与
// 产物校验全部由 Torch 后端实现（models/torch/rvc/inference/model_tools_backend.cpp）在内部
// 调用 rvc::io 完成。

export extern "C++" {

namespace voc::rvc_model_tools {

struct SpeakerEntry {
	std::int64_t id = 0;
	std::string name;
};

/// 只读 .pth 元数据的项目表示（对应官方 load_checkpoint + speaker_count/parse_speaker_info）。
struct SpeakerMetadata {
	std::int64_t speaker_count = 0;
	std::vector<SpeakerEntry> speakers;
};

enum class ToolKind {
	Merge,
	ExtractSmall,
	ChangeInfo,
};

/// 模型工具请求（服务层已完成参数/文件/覆盖校验；可选字段 nullopt 表示自动或未指定）。
struct ToolRequest {
	ToolKind kind = ToolKind::Merge;
	std::string model_a;
	std::string model_b;
	std::string output;
	std::string info;
	double alpha = 0.5;
	std::optional<std::string> version;
	std::optional<std::int64_t> sample_rate;
	std::optional<std::int64_t> f0;
	bool half = true;
	bool force = false;
	std::stop_token stop;
};

/// 产物元数据（权重个数 / version / sr / f0），用于服务层格式化模型摘要。
struct ArtifactInfo {
	std::size_t weight_count = 0;
	std::optional<std::string> version;
	std::optional<std::int64_t> sr;
	std::optional<std::int64_t> f0;
};

/// 读取模型说话人元数据；错误为检查点读取失败的底层原因。
std::expected<SpeakerMetadata, std::string> read_speaker_metadata(const std::string& model_path);

/// 执行融合 / 提取小模型 / 修改说明；错误为底层原因（服务层按操作加前缀）。
std::expected<void, std::string> execute_model_tool(const ToolRequest& request);

/// 读取模型说明（官方 show_info 输出）。
std::expected<std::string, std::string> show_model_info(const std::string& model_path);

/// 读取并校验产物（load_model_weights），只返回项目元数据。
std::expected<ArtifactInfo, std::string> inspect_model_artifact(const std::string& model_path);

} // namespace voc::rvc_model_tools

}
