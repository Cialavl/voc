export module voc.inference.service.rvc.rules;
import std;
import voc.inference.service.rvc;
import voc.foundation.file_identity;
import voc.foundation.paths;
import voc.foundation.text;

// RVC 服务层纯规则（不依赖 Torch / 后端 / GPU，可由 CLI 检查直接单测）：
//   - 说话人 ID 校验（模型声明的 speaker_info 优先，否则退回 n_spk 范围）；
//   - 批处理输入扩展名与覆盖/跳过决策；
//   - 模型工具的输出覆盖冲突、alpha 范围、采样率选项解析；
//   - R01/R04：GPU 插件版本化 ABI 头部校验、v2 请求字段映射、逐项/汇总结果映射；
//   - R03：整批输出冲突预检与批内重名去重（仅依赖 std::filesystem 与 foundation 身份/路径工具）。
// R02/R21 的纯规则需要被不链接本模块的 Torch 后端与 workflows 资产目录复用，见
// compute/rvc/contracts/rvc_offline_rules.h（单测同样覆盖）。

export extern "C++" {

namespace voc {

/// 校验请求的说话人 id。declared_ids 非空时必须命中声明列表；否则 speaker_count > 0 时
/// 必须在 [0, speaker_count) 内；两者都缺失（单说话人/旧模型）时不限制。
/// 错误文案与既有转换会话行为保持一致。
inline std::expected<void, std::string> validate_rvc_speaker_id(
		std::int64_t sid, std::int64_t speaker_count, std::span<const std::int64_t> declared_ids) {
	if (!declared_ids.empty()) {
		const bool declared = std::find(declared_ids.begin(), declared_ids.end(), sid) != declared_ids.end();
		if (!declared) {
			std::string available;
			for (const std::int64_t id : declared_ids) {
				if (!available.empty()) available += ", ";
				available += std::to_string(id);
			}
			return std::unexpected("说话人 ID " + std::to_string(sid) +
				" 未被该模型声明，可用 ID：" + available);
		}
		return {};
	}
	if (speaker_count > 0 && (sid < 0 || sid >= speaker_count)) {
		return std::unexpected("说话人 ID " + std::to_string(sid) +
			" 超出模型说话人范围（可用 ID：0.." + std::to_string(speaker_count - 1) + "）");
	}
	return {};
}

/// 目录/文件批量转换支持的输入扩展名（小写、含点；与 RVC CLI、变声页对话框一致）。
inline bool rvc_batch_input_supported(std::string_view lowercase_extension) noexcept {
	return lowercase_extension == ".wav" || lowercase_extension == ".wave" ||
		   lowercase_extension == ".flac" || lowercase_extension == ".mp3" ||
		   lowercase_extension == ".m4a" || lowercase_extension == ".aac" ||
		   lowercase_extension == ".wma" || lowercase_extension == ".mp4";
}

/// 批量转换遇到已存在的同名输出：仅在未勾选覆盖时跳过（默认覆盖以保持桌面批处理旧语义）。
inline bool rvc_batch_should_skip_existing(bool overwrite, bool output_exists) noexcept {
	return !overwrite && output_exists;
}

/// 模型工具写产物前的覆盖保护：输出已存在且未勾选覆盖时拒绝。
inline bool rvc_output_conflict(bool output_exists, bool force) noexcept {
	return output_exists && !force;
}

/// 融合比例必须落在 0..1（NaN 不满足比较，同样拒绝）。
inline bool rvc_merge_alpha_valid(double alpha) noexcept {
	return alpha >= 0.0 && alpha <= 1.0;
}

/// 模型工具的采样率选项："" = 自动；"32k"/"32000"、"40k"/"40000"、"48k"/"48000"；
/// 其他文本保持自动（与既有解析一致）。
inline std::optional<std::int64_t> parse_rvc_sample_rate_option(std::string_view text) noexcept {
	if (text.empty()) return std::nullopt;
	if (text == "32k" || text == "32000") return 32000;
	if (text == "40k" || text == "40000") return 40000;
	if (text == "48k" || text == "48000") return 48000;
	return std::nullopt;
}

/// 模型工具的 f0 选项：0/1 为显式覆盖，其余（含 -1=自动）不写入覆盖。
inline std::optional<std::int64_t> rvc_f0_override_option(int f0) noexcept {
	if (f0 == 0 || f0 == 1) return static_cast<std::int64_t>(f0);
	return std::nullopt;
}

// ============================================================================
// R01：版本化 ABI 头部校验（宿主/插件/离线单测共用同一判定）
// ============================================================================

/// 校验版本化 ABI 结构头部：api_version 必须等于本端支持版本；struct_size 不得小于本端
/// 已知结构大小（允许同版本未来只在尾部追加字段，插件只读取自己已知的前缀）。
/// subject 为报错主语（如 "RVC GPU 转换插件"）。返回错误文本时不得再读取结构其余字段。
inline std::expected<void, std::string> validate_rvc_gpu_abi_header(
		std::uint32_t api_version, std::size_t struct_size, std::size_t known_size,
		std::uint32_t expected_version, std::string_view subject = "RVC GPU 插件") {
	if (api_version != expected_version) {
		return std::unexpected(std::string(subject) + "接口版本不兼容：收到版本 " +
			std::to_string(api_version) + "，本端要求版本 " + std::to_string(expected_version) +
			"，必须与主程序同版本重建");
	}
	if (struct_size < known_size) {
		return std::unexpected(std::string(subject) + "接口布局不兼容：结构大小 " +
			std::to_string(struct_size) + " 小于本端要求 " + std::to_string(known_size) +
			"，必须与主程序同版本重建");
	}
	return {};
}

// ============================================================================
// R04：v2 转换请求 ↔ voc::RvcOptions 映射与结果回传（模板以便离线单测用真实 ABI 结构体）
// ============================================================================

/// 插件入口：把已通过头部校验的 v2 转换请求完整映射为 voc::RvcOptions。
/// 字符串空指针按空串处理；input_files 仅在 input_file_count > 0 且指针非空时读取。
template <class GpuOptions>
inline RvcOptions rvc_options_from_gpu_request(const GpuOptions& options) {
	const auto text = [](const char* value) { return value == nullptr ? std::string() : std::string(value); };
	RvcOptions request;
	request.input_wav = text(options.input_wav);
	request.output_wav = text(options.output_wav);
	request.rvc_root = text(options.rvc_root);
	request.model_path = text(options.model_path);
	request.index_path = text(options.index_path);
	request.pitch = static_cast<int>(options.pitch);
	request.index_rate = options.index_rate;
	request.protect = options.protect;
	request.rms_mix = options.rms_mix;
	request.resample_sr = static_cast<int>(options.resample_sr);
	request.sid = static_cast<int>(options.sid);
	request.f0_method = text(options.f0_method);
	request.output_format = static_cast<int>(options.output_format);
	request.bitrate_kbps = static_cast<int>(options.bitrate_kbps);
	request.use_cuda = options.use_cuda != 0;
	request.automatic_device = options.automatic_device != 0;
	request.use_directml = options.use_directml != 0;
	request.device_index = static_cast<int>(options.device_index);
	request.use_fp16 = options.use_fp16 != 0;
	request.fp16_mode = text(options.fp16_mode);
	request.x_pad = static_cast<int>(options.x_pad);
	request.x_query = static_cast<int>(options.x_query);
	request.x_center = static_cast<int>(options.x_center);
	request.x_max = static_cast<int>(options.x_max);
	request.seed = static_cast<std::int64_t>(options.seed);
	request.batch = options.batch != 0;
	request.recursive = options.recursive != 0;
	request.overwrite = options.overwrite != 0;
	request.output_dir = text(options.output_dir);
	if (options.input_files != nullptr && options.input_file_count > 0) {
		request.input_files.reserve(static_cast<std::size_t>(options.input_file_count));
		for (std::size_t i = 0; i < static_cast<std::size_t>(options.input_file_count); ++i) {
			request.input_files.push_back(text(options.input_files[i]));
		}
	}
	return request;
}

/// 宿主：把 voc::RvcOptions 完整填入 v2 请求并写入版本化头部（struct_size=sizeof(GpuOptions)、
/// api_version=api_version）。input_files 指向与 options.input_files 等长且同序的字符串指针数组。
template <class GpuOptions>
inline void fill_rvc_gpu_request(const RvcOptions& options, GpuOptions& gpu_options,
		std::uint32_t api_version, const char* const* input_files, std::size_t input_file_count) {
	gpu_options = GpuOptions{};
	gpu_options.struct_size = static_cast<std::uint32_t>(sizeof(GpuOptions));
	gpu_options.api_version = api_version;
	gpu_options.input_wav = options.input_wav.c_str();
	gpu_options.output_wav = options.output_wav.c_str();
	gpu_options.rvc_root = options.rvc_root.c_str();
	gpu_options.model_path = options.model_path.c_str();
	gpu_options.index_path = options.index_path.c_str();
	gpu_options.pitch = options.pitch;
	gpu_options.index_rate = options.index_rate;
	gpu_options.protect = options.protect;
	gpu_options.rms_mix = options.rms_mix;
	gpu_options.resample_sr = options.resample_sr;
	gpu_options.sid = options.sid;
	gpu_options.f0_method = options.f0_method.c_str();
	gpu_options.output_format = options.output_format;
	gpu_options.bitrate_kbps = options.bitrate_kbps;
	gpu_options.use_cuda = options.use_cuda ? 1 : 0;
	gpu_options.automatic_device = options.automatic_device ? 1 : 0;
	gpu_options.use_directml = options.use_directml ? 1 : 0;
	gpu_options.device_index = options.device_index;
	gpu_options.fp16_mode = options.fp16_mode.c_str();
	gpu_options.use_fp16 = options.use_fp16 ? 1 : 0;
	gpu_options.x_pad = options.x_pad;
	gpu_options.x_query = options.x_query;
	gpu_options.x_center = options.x_center;
	gpu_options.x_max = options.x_max;
	gpu_options.seed = options.seed;
	gpu_options.batch = options.batch ? 1 : 0;
	gpu_options.recursive = options.recursive ? 1 : 0;
	gpu_options.overwrite = options.overwrite ? 1 : 0;
	gpu_options.output_dir = options.output_dir.empty() ? nullptr : options.output_dir.c_str();
	gpu_options.input_files = input_file_count > 0 ? input_files : nullptr;
	gpu_options.input_file_count = input_file_count > 0 ? input_file_count : 0;
}

/// 插件入口第一步（R01/R04）：空指针、版本/布局不匹配或请求不完整时返回明确错误，
/// 调用方据此在触碰其他字段/转换/打开设备之前返回 0。
template <class GpuOptions>
inline std::expected<void, std::string> validate_rvc_gpu_convert_request(
		const GpuOptions* options, std::uint32_t expected_version) {
	if (options == nullptr) return std::unexpected(std::string("RVC GPU 模块收到空参数"));
	if (auto header = validate_rvc_gpu_abi_header(options->api_version, options->struct_size,
			sizeof(GpuOptions), expected_version, "RVC GPU 转换插件"); !header) {
		return header;
	}
	if (options->input_file_count > 0 && options->input_files == nullptr) {
		return std::unexpected(std::string("RVC GPU 转换请求不完整：input_file_count > 0 但 input_files 为空"));
	}
	if (options->input_file_count == 0 && (options->input_wav == nullptr || options->input_wav[0] == '\0')) {
		return std::unexpected(std::string("RVC GPU 转换请求缺少输入路径"));
	}
	return {};
}

/// 批量汇总 → RvcOutcome 计数/取消状态（保留 batch/total/ok/skipped/failed/cancelled）。
template <class Summary>
inline void apply_rvc_gpu_summary(const Summary& summary, RvcOutcome& outcome) noexcept {
	outcome.batch = summary.batch != 0;
	outcome.batch_total = static_cast<int>(summary.total);
	outcome.batch_ok = static_cast<int>(summary.ok);
	outcome.batch_skipped = static_cast<int>(summary.skipped);
	outcome.batch_failed = static_cast<int>(summary.failed);
	outcome.cancelled = summary.cancelled != 0;
}

/// 逐项结果（status 0=成功 / 1=跳过 / 2=失败）→ RvcOutcome.out_paths 与 failures。
/// 成功项按回调顺序记入 out_paths；失败项记入 failures（"<输入>：<原因>"，原因为空时用“未知错误”）；
/// 跳过项不产生新产物也不计入失败。模板字段：status、output、input、error。
template <class Items>
inline void apply_rvc_gpu_items(const Items& items, RvcOutcome& outcome) {
	for (const auto& item : items) {
		if (item.status == 0) {
			outcome.out_paths.push_back(item.output);
		} else if (item.status == 2) {
			outcome.failures.push_back(item.input + "：" +
				(item.error.empty() ? std::string("未知错误") : item.error));
		}
	}
}

/// 宿主逐项收集项（item_fn 的宿主侧副本；与 voc::RvcOptions / ABI 解耦的纯值）。
struct RvcGpuItemResult {
	std::size_t index = 0;
	std::string input;
	std::string output;
	int status = 0;   // 0=成功，1=跳过，2=失败
	std::string error;
};

// ============================================================================
// R03：批量输出整批预检与批内重名去重
// ============================================================================

/// 单条批量源项：输入文件（UTF-8）与其在输出目录下的相对子目录（递归目录模式；多选/非递归为空）。
struct RvcBatchSource {
	std::string input;
	std::string relative_parent;
};

/// 规划后的批处理项：output 为最终唯一输出路径（逐项日志/out_paths 用它），
/// requested_output 为按命名规则直接推导、尚未去重的输出路径；renamed 表示因批内重名调整过。
struct RvcBatchItem {
	std::string input;
	std::string output;
	std::string requested_output;
	bool renamed = false;
	bool skip_existing = false;   // overwrite=false 且最终输出已存在（执行时跳过，不产生新产物）
};

struct RvcBatchPlan {
	std::vector<RvcBatchItem> items;
	std::vector<std::string> renames;   // 人可读的重命名记录（调用方写日志）
};

/// 路径身份键：绝对化 + weakly_canonical（解析 . / .. / 符号链接/联接与短名等别名）+
/// Windows 小写折叠，输出 UTF-8。不存在的路径也返回确定性的规范化键。
inline std::string rvc_path_identity_key(std::string_view utf8_path) {
	namespace fs = std::filesystem;
	if (utf8_path.empty()) return {};
	const fs::path original = to_path(utf8_path);
	std::error_code error;
	fs::path key = fs::weakly_canonical(fs::absolute(original, error), error);
	if (error) {
		error.clear();
		key = fs::absolute(original, error);
		if (error) key = original;
	}
	std::wstring text = key.lexically_normal().generic_wstring();
	for (wchar_t& ch : text) ch = static_cast<wchar_t>(std::towlower(ch));
	return wide_to_utf8(text);
}

/// 已有文件的等价身份键（卷序列号:文件索引；硬链接/大小写/别名均命中同一身份）。
/// 文件不存在或无法取得身份时返回空串（此时仅按规范化路径键判定）。
inline std::string rvc_file_identity_key(std::string_view utf8_path) {
	if (utf8_path.empty()) return {};
	const FileIdentity identity = file_identity(std::string(utf8_path));
	if (identity.volume == 0 && identity.id == 0) return {};
	return std::to_string(identity.volume) + ":" + std::to_string(identity.id);
}

/// 把 UTF-8 路径转为 std::filesystem::path 再取 UTF-8（与 conversion_session 的 to_utf8_path 同口径）。
inline std::string rvc_path_utf8(const std::filesystem::path& path) {
	const auto text = path.u8string();
	return std::string(reinterpret_cast<const char*>(text.c_str()), text.size());
}

/// 批量项的计划输出路径：<output_dir>/<relative_parent>/<stem>[_<suffix>]<extension>。
/// suffix=1 时无后缀（与既有命名一致）；批内重名时调用方传 2、3… 生成 _2、_3…
inline std::string rvc_batch_output_path(std::string_view input_path, std::string_view relative_parent,
		std::string_view output_dir, std::string_view extension, int suffix = 1) {
	namespace fs = std::filesystem;
	const fs::path input = to_path(input_path);
	const fs::path parent = relative_parent.empty() ? fs::path{} : to_path(relative_parent);
	std::wstring filename = input.stem().wstring();
	if (suffix > 1) filename += L"_" + std::to_wstring(suffix);
	filename += utf8_to_wide(std::string(extension));
	const fs::path output = to_path(output_dir) / parent / fs::path(std::move(filename));
	return rvc_path_utf8(output);
}

/// 整批预检 + 输出名规划（纯规则，不修改文件系统）：
///   1. 重复输入按身份键去重（保留先出现者）；
///   2. 任一输出命中任一输入（规范化路径键相同，或输出已存在且与任一输入是同一文件身份）→
///      返回错误，由调用方在开始推理前抛出，整批不写任何文件（与 overwrite 无关）；
///   3. 批内输出重名（不同目录同名、同名异扩展名、大小写差异等）→ 对后出现者按出现顺序追加
///      _2、_3… 直到唯一；若重命名后的候选路径又命中任一输入，同样阻止整批；
///   4. overwrite=false 时已存在的最终输出标记 skip_existing（不重命名、不覆盖）。
inline std::expected<RvcBatchPlan, std::string> plan_rvc_batch_outputs(
		std::span<const RvcBatchSource> sources, std::string_view output_dir,
		std::string_view output_extension, bool overwrite) {
	RvcBatchPlan plan;
	if (output_dir.empty()) return std::unexpected(std::string("批量转换缺少输出目录（--out-dir）"));
	std::vector<RvcBatchSource> unique_sources;
	std::set<std::string> input_keys;
	std::set<std::string> input_file_ids;
	for (const auto& source : sources) {
		if (source.input.empty()) continue;
		const std::string key = rvc_path_identity_key(source.input);
		if (!input_keys.insert(key).second) continue;
		unique_sources.push_back(source);
		if (const std::string id = rvc_file_identity_key(source.input); !id.empty()) input_file_ids.insert(id);
	}
	const auto conflict_of = [&](const std::string& output) -> std::optional<std::string> {
		if (input_keys.contains(rvc_path_identity_key(output))) {
			return "批量输出路径与输入文件冲突：" + output + " 命中输入文件，请选择其他输出目录";
		}
		const std::string file_id = rvc_file_identity_key(output);
		if (!file_id.empty() && input_file_ids.contains(file_id)) {
			return "批量输出路径与输入文件是同一文件（等价文件身份）：" + output + "，请选择其他输出目录";
		}
		return std::nullopt;
	};
	std::set<std::string> used_output_keys;
	for (const auto& source : unique_sources) {
		const std::string requested = rvc_batch_output_path(source.input, source.relative_parent, output_dir, output_extension);
		std::string chosen;
		int suffix = 1;
		for (;;) {
			chosen = suffix == 1 ? requested
								 : rvc_batch_output_path(source.input, source.relative_parent, output_dir, output_extension, suffix);
			if (auto error = conflict_of(chosen)) return std::unexpected(*error);
			const std::string key = rvc_path_identity_key(chosen);
			if (used_output_keys.insert(key).second) break;
			++suffix;
		}
		RvcBatchItem item;
		item.input = source.input;
		item.requested_output = requested;
		item.output = chosen;
		item.renamed = suffix > 1;
		item.skip_existing = rvc_batch_should_skip_existing(overwrite, path_exists(chosen));
		if (item.renamed) {
			plan.renames.push_back("批内输出重名：" + requested + " → " + chosen + "（输入 " + source.input + "）");
		}
		plan.items.push_back(std::move(item));
	}
	return plan;
}

} // namespace voc

}
