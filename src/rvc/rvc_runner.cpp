#include "rvc/rvc_runner.h"

#include "core/fsutil.h"
#include "core/text.h"

#include "rvc/rvc_gpu_api.h"

#include "rvc/core/audio.hpp"
#include "rvc/core/precision.hpp"
#include "rvc/index/index.hpp"
#include "rvc/index/index_match.hpp"
#include "rvc/io/audio_encoder.hpp"
#include "rvc/io/checkpoint.hpp"
#include "rvc/io/model_tools.hpp"

#include <sstream>
#include <windows.h>
#include "rvc/models/dml/ort_dml.hpp"
#include "rvc/models/fcpe.hpp"
#include "rvc/models/hubert.hpp"
#include "rvc/models/rmvpe.hpp"
#include "rvc/models/synthesizer.hpp"
#include "rvc/pipeline/offline.hpp"
#include <ATen/DeviceAccelerator.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using RvcGpuConvertFn = VocRvcGpuConvertFn;

RvcGpuConvertFn load_rvc_gpu_convert() {
    static const RvcGpuConvertFn fn = []() -> RvcGpuConvertFn {
        std::vector<std::string> candidates;
        if (const char* env = std::getenv("VOC_RVC_GPU_DLL"); env != nullptr && *env != '\0')
            candidates.emplace_back(env);
        candidates.push_back(voc::path_join(voc::exe_directory(), "rvc_gpu.dll"));
        for (const std::string& candidate : candidates) {
            if (!voc::path_exists(candidate)) continue;
            HMODULE module = LoadLibraryW(voc::to_path(candidate).c_str());
            if (module == nullptr) continue;
            auto convert = reinterpret_cast<RvcGpuConvertFn>(
                GetProcAddress(module, "voc_rvc_gpu_convert"));
            if (convert != nullptr) return convert;
            FreeLibrary(module);
        }
        return nullptr;
    }();
    return fn;
}

} // namespace

namespace voc {

namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
	return std::chrono::duration<double>(Clock::now() - start).count();
}

std::string join_path(const std::string& a, const std::string& b) {
	return path_join(a, b);
}

// 取值或抛出错误字符串（rvc 接口返回 std::expected）
template<class T>
T unwrap(std::expected<T, std::string> value, const std::string& what) {
	if (!value) throw std::runtime_error(what + "：" + value.error());
	return std::move(*value);
}

// UTF-8 路径 ↔ std::filesystem::path（中文路径必须走 u8string，不能用 ANSI 解释）
std::string to_utf8_path(const std::filesystem::path& path) {
	const auto text = path.u8string();
	return std::string(reinterpret_cast<const char*>(text.c_str()), text.size());
}

std::string lower_extension(const std::filesystem::path& path) {
	std::string ext = to_utf8_path(path.extension());
	for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
	return ext;
}

/// 批量转换支持的输入扩展名（与 lib/rvc CLI、变声页对话框一致）。
bool is_supported_batch_input(const std::filesystem::path& path) {
	const std::string ext = lower_extension(path);
	return ext == ".wav" || ext == ".wave" || ext == ".flac" || ext == ".mp3" || ext == ".m4a" ||
		   ext == ".aac" || ext == ".wma" || ext == ".mp4";
}

// —— 输出格式（RVC 引擎能力在应用层的接线；默认 WAV 16-bit，与旧行为一致）——
struct OutputFormatSpec {
	rvc::io::AudioFormat format = rvc::io::AudioFormat::Wav;
	int wav_bits = 16;
	const char* extension = ".wav";
	const char* label = "WAV 16-bit";
};

OutputFormatSpec format_spec(int code) {
	switch (code) {
	case 1: return {rvc::io::AudioFormat::Wav, 24, ".wav", "WAV 24-bit"};
	case 2: return {rvc::io::AudioFormat::Wav, 32, ".wav", "WAV 32-bit float"};
	case 3: return {rvc::io::AudioFormat::Flac, 16, ".flac", "FLAC"};
	case 4: return {rvc::io::AudioFormat::Mp3, 16, ".mp3", "MP3"};
	case 5: return {rvc::io::AudioFormat::M4a, 16, ".m4a", "M4A"};
	default: return {};
	}
}

struct BatchJob {
	std::string input;
	std::string output;
};

/// 目录批处理使用源版的 <stem>.<fmt>，递归时保留相对子目录。
std::vector<BatchJob> collect_batch_jobs(const RvcOptions& options) {
	namespace fs = std::filesystem;
	const fs::path input_dir = to_path(options.input_wav);
	std::error_code ec;
	if (options.input_files.empty() && !fs::is_directory(input_dir, ec)) {
		throw std::runtime_error("批量输入不是目录：" + options.input_wav);
	}
	if (options.output_dir.empty()) {
		throw std::runtime_error("批量转换缺少输出目录（--out-dir）");
	}
	const fs::path output_dir = to_path(options.output_dir);
	if (fs::exists(output_dir, ec) && !fs::is_directory(output_dir, ec)) {
		throw std::runtime_error("批量输出路径已存在且不是目录：" + options.output_dir);
	}
	std::vector<std::pair<fs::path, fs::path>> files;   // (file, relative_parent)
	if (!options.input_files.empty()) {
		for (const auto& path : options.input_files) files.emplace_back(to_path(path), fs::path{});
	} else if (options.recursive) {
		for (auto it = fs::recursive_directory_iterator(
					 input_dir, fs::directory_options::skip_permission_denied, ec);
			 it != fs::recursive_directory_iterator(); it.increment(ec)) {
			if (ec) break;
			if (!it->is_regular_file(ec)) continue;
			if (!is_supported_batch_input(it->path())) continue;
			const auto relative = fs::relative(it->path(), input_dir, ec);
			files.emplace_back(it->path(), ec ? fs::path{} : relative.parent_path());
		}
	} else {
		for (auto it = fs::directory_iterator(
					 input_dir, fs::directory_options::skip_permission_denied, ec);
			 it != fs::directory_iterator(); it.increment(ec)) {
			if (ec) break;
			if (!it->is_regular_file(ec)) continue;
			if (is_supported_batch_input(it->path())) files.emplace_back(it->path(), fs::path{});
		}
	}
	if (files.empty()) {
		throw std::runtime_error(
			"目录里没有受支持的音频文件（wav/flac/mp3/m4a/aac/wma/mp4）：" + options.input_wav);
	}
	std::sort(files.begin(), files.end(),
		[](const auto& lhs, const auto& rhs) { return lhs.first < rhs.first; });
	files.erase(std::unique(files.begin(), files.end()), files.end());

	const std::string output_ext = format_spec(options.output_format).extension;
	std::vector<BatchJob> jobs;
	jobs.reserve(files.size());
	for (const auto& [file, relative_parent] : files) {
		const auto name = to_path(to_utf8_path(file.stem()) + output_ext);
		const auto output = output_dir / relative_parent / name;
		jobs.push_back(BatchJob{to_utf8_path(file), to_utf8_path(output)});
	}
	return jobs;
}

} // namespace

// ============================================================================
// 进程级 fp16 偏好 / 模型说话人元数据
// ============================================================================

namespace {

// UI 线程写、推理线程读，用原子量保证无数据竞争（静态存储，生命周期贯穿进程）。
std::atomic<bool>& fp16_preference() {
	static std::atomic<bool> enabled{false};
	return enabled;
}

} // namespace

void set_rvc_fp16_preference(bool enabled) {
	fp16_preference().store(enabled, std::memory_order_release);
}

bool rvc_fp16_preference() {
	return fp16_preference().load(std::memory_order_acquire);
}

std::expected<RvcModelSpeakerInfo, std::string> inspect_rvc_model_speakers(const std::string& model_path) {
	if (model_path.empty()) return std::unexpected(std::string{"模型路径为空"});
	if (!path_exists(model_path)) return std::unexpected("模型不存在：" + model_path);
	auto checkpoint = rvc::io::load_checkpoint(to_path(model_path));
	if (!checkpoint) return std::unexpected("读取模型失败：" + checkpoint.error());
	RvcModelSpeakerInfo info;
	const int64_t count = rvc::io::speaker_count(*checkpoint);
	info.speaker_count = count > 0 ? static_cast<int>(count) : 0;
	for (const auto& entry : rvc::io::parse_speaker_info(*checkpoint, count)) {
		info.speakers.push_back(RvcSpeakerEntry{static_cast<int>(entry.id), entry.name});
	}
	return info;
}

// ============================================================================
// 模型缓存
// ============================================================================

struct RvcRunner::Cache {
	std::string key;
	torch::Device device{torch::kCPU};
	torch::ScalarType dtype = torch::kFloat32;
	std::shared_ptr<rvc::models::dml::DmlBackend> dml;
	std::unique_ptr<rvc::models::HubertModel> hubert;
	std::unique_ptr<rvc::models::Rmvpe> rmvpe;
	std::unique_ptr<rvc::models::Fcpe> fcpe;   // 仅 f0_method=="fcpe" 时惰性加载
	std::shared_ptr<rvc::models::Synthesizer> synthesizer;
	std::shared_ptr<const rvc::index::FaissIndex> index;
	int target_sample_rate = 48000;
	int64_t speaker_count = 0;                    // 模型 n_spk（emb_g 行数）
	std::vector<rvc::io::SpeakerEntry> speakers;  // speaker_info 规范化结果（可能为空）
};

RvcRunner::RvcRunner() = default;

RvcRunner::~RvcRunner() {
	stop_.request_stop();
	if (thread_.joinable()) thread_.join();
}

bool RvcRunner::unload_model() {
	if (busy()) return false;
	release_cached_model();
	return true;
}

void RvcRunner::release_cached_model() {
	const bool had_cuda_model = cache_ && cache_->device.is_cuda();
	cache_.reset();
	if (had_cuda_model) at::accelerator::emptyCache();
}

bool RvcRunner::start(RvcOptions options) {
	if (running_.load(std::memory_order_acquire)) return false;
	if (thread_.joinable()) thread_.join();
	{
		std::lock_guard<std::mutex> lock(mutex_);
		lines_.clear();
		has_progress_ = false;
		has_outcome_ = false;
		progress_ = RvcProgress{};
		outcome_ = RvcOutcome{};
	}
	stop_ = std::stop_source{};
	running_.store(true, std::memory_order_release);
	thread_ = std::thread([this, opts = std::move(options)]() mutable {
		run(std::move(opts), stop_.get_token());
	});
	return true;
}

void RvcRunner::cancel() {
	stop_.request_stop();   // 空闲时调用无副作用；run 在阶段边界检查并退出
}

void RvcRunner::run(RvcOptions options, std::stop_token token) {
	struct Cancelled {};
	const auto started = Clock::now();
	RvcOutcome outcome;
	auto cancelled = [&] { return token.stop_requested(); };
	auto finish = [&] {
		outcome.elapsed_seconds = seconds_since(started);
		{
			std::lock_guard<std::mutex> lock(mutex_);
			outcome_ = std::move(outcome);
			has_outcome_ = true;
		}
		running_.store(false, std::memory_order_release);
	};
	auto fail = [&](std::string message) {
		outcome.ok = false;
		outcome.error = std::move(message);
		push_line("RVC 失败：" + outcome.error, 4);
		finish();
	};

#ifndef VOC_RVC_GPU_MODULE
	if ((options.use_cuda || options.automatic_device) && !options.use_directml) {
		if (RvcGpuConvertFn convert = load_rvc_gpu_convert()) {
			push_line("[GPU] 使用运行时模块 rvc_gpu.dll", 0);
			struct CallbackContext {
				RvcRunner* self = nullptr;
				std::stop_token token;
			} context{this, token};
			const auto log_callback = [](void* user, const char* text, int level) {
				static_cast<CallbackContext*>(user)->self->push_line(text == nullptr ? "" : text, level);
			};
			const auto progress_callback = [](void* user, float fraction, const char* stage) {
				static_cast<CallbackContext*>(user)->self->push_progress(fraction, stage == nullptr ? "" : stage);
			};
			const auto cancel_callback = [](void* user) -> int {
				return static_cast<CallbackContext*>(user)->token.stop_requested() ? 1 : 0;
			};
			VocRvcGpuOptions gpu_options{};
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
			char gpu_error[1024]{};
			char gpu_out[2048]{};
			float gpu_audio_seconds = 0.0F;
			double gpu_elapsed = 0.0;
			const int ok = convert(&gpu_options, &context, log_callback, progress_callback, cancel_callback,
				gpu_error, static_cast<int>(sizeof(gpu_error)), gpu_out, static_cast<int>(sizeof(gpu_out)),
				&gpu_audio_seconds, &gpu_elapsed);
			if (ok != 0) {
				outcome.ok = true;
				outcome.out_path = gpu_out;
				outcome.audio_seconds = gpu_audio_seconds;
				outcome.elapsed_seconds = gpu_elapsed;
				finish();
				return;
			}
			const std::string gpu_failure = gpu_error[0] != '\0' ? gpu_error : "RVC GPU 模块失败";
			if (token.stop_requested()) {
				outcome.cancelled = true;
				outcome.ok = false;
				outcome.error = "已取消";
				finish();
				return;
			}
			if (!options.automatic_device) {
				fail(gpu_failure);
				return;
			}
			push_line("RVC GPU 模块不可用，回退 CPU：" + gpu_failure, 3);
		}
	}
#endif

	try {
		// —— 设备探测：voc 主 exe 默认按 CPU-only 链接 libtorch（TVLIB_WITH_CUDA=OFF），
		//    此时 cuda 张量会报 "Could not run ... with arguments from the 'CUDA' backend"。
		//    这里做一次真实 CUDA 分配探测，失败就回退 CPU（GPU 需构建时启用了 CUDA 链接才可用）。——
		bool use_cuda = options.use_cuda;
		bool use_directml = options.use_directml;
		if (options.automatic_device) {
			const auto cuda = rvc::core::select_cuda_inference_device();
			use_cuda = cuda.has_value();
			use_directml = !cuda;
			options.device_index = cuda.value_or(0);
		}
		if (use_cuda) {
			try {
				auto probe = torch::zeros({1}, torch::TensorOptions().dtype(torch::kFloat32)
												  .device(torch::Device(torch::kCUDA, options.device_index)));
				(void)probe;
			} catch (const std::exception& error) {
				push_line("CUDA 不可用：" + std::string(error.what()), 3);
				use_cuda = false;
				use_directml = options.automatic_device;
				if (use_directml) options.device_index = 0;
			}
		}
		options.use_cuda = use_cuda;

		// —— 精度三态（官方 configs/config.py:21-44::get_device_dtype_sm 的 C++ 等价）——
		//    fp16_mode（RvcOptions）:"auto"/"on"/"off"；空 = 旧调用方语义（use_fp16/进程偏好）；
		//    旧调用方显式 use_fp16=true（或 GUI 勾选同步的进程偏好）仍视为强制 on，保证向后兼容。
		std::string mode_text = options.fp16_mode;
		const bool legacy_requested = options.use_fp16 || rvc_fp16_preference();
		if (mode_text.empty()) {
			mode_text = legacy_requested ? "on" : "off";
		} else if (legacy_requested) {
			mode_text = "on";
		}
		const auto precision_mode =
			rvc::core::parse_precision_mode(mode_text).value_or(rvc::core::PrecisionMode::Auto);
		const auto precision = rvc::core::resolve_precision(precision_mode, use_cuda, options.device_index);
		// fp16 只在 CUDA 真正可用时启用；回退 CPU 时强制 fp32（模型类也拒绝 CPU + half）。
		const bool use_fp16 = use_cuda && precision.use_fp16;
		const torch::ScalarType dtype = use_fp16 ? torch::kHalf : torch::kFloat32;
		push_line(std::string("[audit] 精度：") + std::string(rvc::core::precision_mode_name(precision_mode)) +
					  " → " + precision.reason,
				  3);

		// —— 索引解析（官方 infer/cli.py::resolve_index + infer/vc/utils.py::get_index_path_from_model）——
		//    index_rate==0 → 官方提前返回 ""（显式索引也忽略）；显式路径 → trained→added；
		//    空路径 → 按模型名 experiment + 说话人自动匹配 added 索引；找不到报可读错误（不静默降级）。
		std::string resolved_index_path;
		if (options.index_rate > 0.0F) {
			if (!options.index_path.empty()) {
				const std::filesystem::path explicit_path =
					rvc::index::resolve_added_index_path(to_path(options.index_path));
				if (!path_exists(to_utf8_path(explicit_path))) {
					throw std::runtime_error("索引不存在：" + to_utf8_path(explicit_path) +
											 "（需指向 added_*.index；trained 名会自动替换成 added）");
				}
				resolved_index_path = to_utf8_path(explicit_path);
				push_line("索引（显式）：" + resolved_index_path, 1);
			} else {
				rvc::index::IndexMatchOptions match_options;
				match_options.roots =
					rvc::index::default_index_roots(to_path(options.rvc_root), to_path(options.model_path));
				match_options.speaker_id = options.sid;
				const auto match = rvc::index::find_matching_index(options.model_path, match_options);
				if (match.path.empty()) {
					// 官方 WebUI（webui.py:249-254 report_missing_index/infer_check_index 语义）：
					// 自动匹配没有结果时按「不使用索引继续推理」处理（库层/官方 pipeline 静默跳过检索），
					// 仅提示用户；显式给出但不存在的索引路径仍按上面分支报错。
					std::string roots_text;
					for (const auto& root : match_options.roots) {
						roots_text += "\n  - " + to_utf8_path(root);
					}
					push_line("[warn] 未找到与模型 " + path_filename(options.model_path) +
								  "（experiment=\"" + match.experiment + "\"）和说话人 " +
								  std::to_string(options.sid) +
								  " 匹配的 added 索引，将不使用索引继续推理（检索已跳过）。已搜索：" +
								  roots_text,
							  4);
				} else {
					resolved_index_path = to_utf8_path(match.path);
					push_line("[audit] 索引：自动匹配 → " + resolved_index_path +
								  "（experiment=" + match.experiment + "）",
							  3);
				}
			}
		} else if (!options.index_path.empty()) {
			push_line("索引率 0：忽略已选索引（官方 resolve_index 语义）", 3);
		}

		// —— 模型加载（缓存命中则复用）——
		const std::string device_tag = use_cuda ? "cuda" : use_directml ?
			(options.automatic_device ? "dml-auto" : "dml") : "cpu";
		const std::string precision_tag = use_fp16 ? "fp16" : "fp32";
		// 缓存 key 带精度/卡号/实际索引：切换 fp16/fp32、卡号或自动匹配结果时重新加载。
		const std::string key = options.rvc_root + "|" + options.model_path + "|" + resolved_index_path + "|" +
				device_tag + "|" + std::to_string(options.device_index) + "|" + precision_tag;
		if (!cache_ || cache_->key != key) {
			push_progress(0.02F, "释放旧模型");
			release_cached_model();
			if (cancelled()) throw Cancelled{};

			auto cache = std::make_unique<Cache>();
			cache->key = key;
			cache->device = use_cuda ? torch::Device(torch::kCUDA, options.device_index)
									 : torch::Device(torch::kCPU);
			cache->dtype = dtype;

			const std::string hubert_bin = join_path(join_path(options.rvc_root, "assets/hubert_base"), "pytorch_model.bin");
			const std::string hubert_cfg = join_path(join_path(options.rvc_root, "assets/hubert_base"), "config.json");
			if (!path_exists(hubert_bin)) throw std::runtime_error("缺少 HuBERT 权重：" + hubert_bin);
			if (!path_exists(hubert_cfg)) throw std::runtime_error("缺少 HuBERT 配置：" + hubert_cfg);
			if (!path_exists(options.model_path)) throw std::runtime_error("模型不存在：" + options.model_path);

			push_line("加载 HuBERT：" + hubert_bin, 1);
			push_progress(0.10F, "加载 HuBERT");
			auto hubert_ckpt = unwrap(rvc::io::load_checkpoint(to_path(hubert_bin)), "读取 HuBERT 权重");
			cache->hubert = unwrap(rvc::models::HubertModel::load(hubert_ckpt, to_path(hubert_cfg)), "初始化 HuBERT");
			cache->hubert->to(cache->device, cache->dtype);

			push_line("加载 net_g：" + options.model_path, 1);
			push_progress(0.45F, "加载 net_g");
			auto model_ckpt = unwrap(rvc::io::load_checkpoint(to_path(options.model_path)), "读取模型");
			cache->synthesizer = unwrap(rvc::models::Synthesizer::load(model_ckpt), "初始化模型");
			cache->synthesizer->to(cache->device, cache->dtype);
			if (use_directml) {
				rvc::models::dml::DmlOptions dml_options;
				dml_options.rvc_root = to_path(options.rvc_root);
				dml_options.model_path = to_path(options.model_path);
				dml_options.adapter_index = options.device_index;
				auto backend = rvc::models::dml::DmlBackend::load(dml_options,
					cache->synthesizer);
				if (backend && (*backend)->info().execution_provider == "dml") {
					cache->dml = std::move(*backend);
					push_line("DirectML · " + rvc::models::dml::adapter_name(options.device_index)
						+ (cache->dml->info().generated_net_g ? " · 从检查点生成 net_g" : " · 使用配套 net_g"), 1);
				} else {
					const std::string error = backend
						? "没有可用的 DirectML 执行提供程序" : backend.error();
					if (!options.automatic_device) throw std::runtime_error(error);
					push_line("DirectML 不可用，回退原生 CPU：" + error, 3);
				}
			}
			cache->target_sample_rate = static_cast<int>(cache->synthesizer->config().sr);
			if (cache->target_sample_rate <= 0) throw std::runtime_error("模型采样率无效");
			// 说话人数与 speaker_info（官方 infer/cli.py::load_model_metadata 语义）
			cache->speaker_count = cache->synthesizer->config().spk_embed_dim;
			cache->speakers = rvc::io::parse_speaker_info(model_ckpt, cache->speaker_count);
			push_line("说话人数 " + std::to_string(cache->speaker_count) + "（speaker_info 声明 "
					+ std::to_string(cache->speakers.size()) + " 个）",
					0);

			if (!resolved_index_path.empty()) {
				push_line("加载索引：" + resolved_index_path, 1);
				push_progress(0.55F, "加载索引");
				cache->index = unwrap(rvc::index::FaissIndex::load(to_path(resolved_index_path)), "读取 faiss 索引");
			}
			// 精度标签：CUDA fp16 / CUDA fp32 / CPU fp32（审计行：落盘可见的精度决策）
			const std::string precision_label = cache->dml ? "DirectML fp32" :
				use_cuda ? (use_fp16 ? "CUDA fp16" : "CUDA fp32") : "CPU fp32";
			push_line("[audit] 模型就绪 · 采样率 " + std::to_string(cache->target_sample_rate) + " · "
					+ precision_label,
				3);
			cache_ = std::move(cache);
		} else {
			push_progress(0.55F, "复用已加载模型");
			push_line("复用已加载模型（换音频不重新加载）", 0);
		}

		if (cancelled()) throw Cancelled{};

		// —— 说话人 ID 校验：声明了 speaker_info 时只允许声明集合，否则要求 0..n_spk-1 ——
		{
			const auto& speakers = cache_->speakers;
			const int64_t n_spk = cache_->speaker_count;
			if (!speakers.empty()) {
				const bool declared = std::any_of(speakers.begin(), speakers.end(),
						[&](const rvc::io::SpeakerEntry& entry) { return entry.id == options.sid; });
				if (!declared) {
					std::string available;
					for (const auto& entry : speakers) {
						if (!available.empty()) available += ", ";
						available += std::to_string(entry.id);
					}
					throw std::runtime_error("说话人 ID " + std::to_string(options.sid)
							+ " 未被该模型声明，可用 ID：" + available);
				}
			} else if (n_spk > 0 && (options.sid < 0 || options.sid >= n_spk)) {
				throw std::runtime_error("说话人 ID " + std::to_string(options.sid)
						+ " 超出模型说话人范围（可用 ID：0.." + std::to_string(n_spk - 1) + "）");
			}
		}

		// —— 推理选项（单文件 / 批处理共用）——
		rvc::pipeline::OfflineOptions pipeline_options;
		pipeline_options.f0_up_key = options.pitch;
		pipeline_options.index_rate = options.index_rate;
		pipeline_options.protect = options.protect;
		pipeline_options.rms_mix_rate = options.rms_mix;
		pipeline_options.resample_sr = options.resample_sr;
		pipeline_options.sid = options.sid;
		pipeline_options.f0_method = cache_->synthesizer->config().if_f0 != 0 ? options.f0_method : "none";
		pipeline_options.index = cache_->index;
		pipeline_options.device = cache_->device;
		pipeline_options.dtype = cache_->dtype;
		if (cache_->dml) {
			pipeline_options.backend = rvc::pipeline::OfflineOptions::Backend::Dml;
			pipeline_options.dml = cache_->dml;
		}
		rvc::pipeline::apply_device_chunk_profile(pipeline_options);
		// 显式切段分档（GUI「进阶」）：自动档位算完后逐项覆盖（-1 = 保持自动）。
		if (options.x_pad >= 1) pipeline_options.x_pad = options.x_pad;
		if (options.x_query >= 1) pipeline_options.x_query = options.x_query;
		if (options.x_center >= 1) pipeline_options.x_center = options.x_center;
		if (options.x_max >= 1) pipeline_options.x_max = options.x_max;
		if (cache_->device.is_cuda()) {
			push_line("[audit] 切段分档：x_pad=" + std::to_string(pipeline_options.x_pad)
					+ " x_query=" + std::to_string(pipeline_options.x_query)
					+ " x_center=" + std::to_string(pipeline_options.x_center)
					+ " x_max=" + std::to_string(pipeline_options.x_max),
					3);
		}

		// 单文件/批量共用的单文件处理：解码 → 16k → 峰值归一化 → 推理 → 写 WAV。
		// base/span：该文件在整体进度区间里的起点与占比（批量时按文件数均分）。
		// 返回输出音频时长（秒）；失败抛异常（批量模式下由调用方收集，不中断整批）。
		auto process_one = [&](const std::string& input_path, const std::string& output_path, float base,
							   float span) -> float {
			// 多格式输入：WAV 走原 load_wav（行为/数值不变）；flac/mp3/m4a/aac/wma 等走
			// Media Foundation 解码（lib/rvc core/audio_decode.cpp，零新增链接依赖）。
			push_progress(base + span * 0.02F, "读取音频");
			auto audio = unwrap(rvc::core::load_audio(to_path(input_path)), "读取输入音频");
			{
				std::string ext = path_extension(input_path);
				for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
				push_line("输入：" + (ext.empty() ? std::string("音频") : ext) + "，"
						+ std::to_string(audio.sample_rate) + " Hz，"
						+ std::to_string(audio.samples.numel()) + " 采样",
					0);
			}
			if (cancelled()) throw Cancelled{};

			if (audio.sample_rate != 16000) {
				push_progress(base + span * 0.14F, "重采样到 16 kHz");
				audio = unwrap(rvc::core::resample_inference_input(audio), "输入重采样");
				push_line("已重采样到 16 kHz", 0);
			}

			// 官方 vc_single（infer/vc/modules.py:243-245）：16k 后按峰值归一化，峰值 > 0.95 才衰减。
			{
				const double peak_before = audio.samples.abs().max().item<double>();
				audio.samples = rvc::core::normalize_input_peak(audio.samples, 0.95);
				if (peak_before > 0.95) {
					char line[96];
					std::snprintf(line, sizeof(line), "输入峰值 %.3f > 0.95，已按官方口径归一化",
						peak_before);
					push_line(line, 0);
				}
			}

			if (cancelled()) throw Cancelled{};

			// 复现性：--seed >= 0 时每个文件推理前重置 torch RNG（与 CLI 批处理一致，
			// 保证单文件/批量结果可逐字节对拍）。
			if (options.seed >= 0) {
				torch::manual_seed(static_cast<std::uint64_t>(options.seed));
			}
			if (pipeline_options.f0_method == "rmvpe" && !cache_->rmvpe) {
				const std::string rmvpe_pt = join_path(join_path(options.rvc_root, "assets/rmvpe"), "rmvpe.pt");
				if (!path_exists(rmvpe_pt)) throw std::runtime_error("缺少 RMVPE 权重：" + rmvpe_pt);
				push_line("加载 RMVPE：" + rmvpe_pt, 1);
				auto checkpoint = unwrap(rvc::io::load_checkpoint(to_path(rmvpe_pt)), "读取 RMVPE 权重");
				auto rmvpe = unwrap(rvc::models::Rmvpe::load(checkpoint), "初始化 RMVPE");
				rmvpe->to(cache_->device, cache_->dtype);
				cache_->rmvpe = std::move(rmvpe);
			}
			if (pipeline_options.f0_method == "fcpe" && !cache_->fcpe) {
				const std::string fcpe_pt = join_path(join_path(options.rvc_root, "assets/fcpe"), "fcpe.pt");
				if (!path_exists(fcpe_pt)) {
					throw std::runtime_error("缺少 FCPE 模型：" + fcpe_pt +
											 "（用 code/lib/rvc/tools/ref/export_fcpe.py 导出）");
				}
				push_line("加载 FCPE：" + fcpe_pt, 1);
				cache_->fcpe = unwrap(rvc::models::Fcpe::load(to_path(fcpe_pt), cache_->dml), "初始化 FCPE");
				push_line(cache_->fcpe->uses_directml() ? "FCPE 后端：DirectML" : "FCPE 后端：Torch CPU", 1);
			}
			push_progress(base + span * 0.28F, "推理中（大段音频需要数十秒）");
			const auto run = [&] {
				if (cache_->dml) {
					rvc::pipeline::OfflinePipeline pipeline(cache_->dml, cache_->synthesizer->config(),
						pipeline_options, cache_->rmvpe.get(), cache_->fcpe.get());
					return pipeline.process(audio.samples);
				}
				rvc::pipeline::OfflinePipeline pipeline(*cache_->hubert, *cache_->synthesizer,
					cache_->rmvpe.get(), pipeline_options, cache_->fcpe.get());
				return pipeline.process(audio.samples);
			};
			torch::Tensor converted = unwrap(run(), "RVC 推理");
			// 与官方一致：设置了输出重采样（>=16k）时，写出采样率跟随 resample_sr，
			// 否则用模型自身采样率（pipeline.process 内已完成重采样，见 offline.cpp）。
			const int out_sr = (options.resample_sr >= 16000) ? options.resample_sr
				: cache_->target_sample_rate;
			push_progress(base + span * 0.92F, "写输出音频");

			if (cancelled()) throw Cancelled{};

			if (!output_path.empty()) {
				// 批量产物可能保留多级相对子目录（--recursive），必须递归创建；
				// voc::ensure_directory 只建一层（CreateDirectoryW），这里直接用 std::filesystem。
				const std::string parent = path_parent(output_path);
				if (!parent.empty()) {
					std::error_code directory_error;
					std::filesystem::create_directories(to_path(parent), directory_error);
				}
			}
			rvc::io::AudioWriteOptions write_options;
			const OutputFormatSpec output_spec = format_spec(options.output_format);
			write_options.format = output_spec.format;
			write_options.wav_bits = output_spec.wav_bits;
			write_options.bitrate_kbps = options.bitrate_kbps;
			if (auto saved =
					rvc::io::write_audio_file(to_path(output_path), converted, out_sr, write_options);
				!saved)
				throw std::runtime_error("写输出音频：" + saved.error());
			return out_sr > 0 ? static_cast<float>(converted.numel()) / static_cast<float>(out_sr) : 0.0F;
		};

		const bool batch = options.batch || !options.input_files.empty() || std::filesystem::is_directory(to_path(options.input_wav));
		{
			const OutputFormatSpec output_spec = format_spec(options.output_format);
			std::string format_line = std::string("[audit] 输出格式：") + output_spec.label;
			if (output_spec.format == rvc::io::AudioFormat::Mp3 ||
				output_spec.format == rvc::io::AudioFormat::M4a) {
				format_line += "，码率 " + std::to_string(options.bitrate_kbps) + " kbps";
			}
			format_line += std::string("（扩展名 ") + output_spec.extension + "）";
			push_line(format_line, 3);
		}
		if (options.seed >= 0) {
			push_line("[audit] 随机种子 = " + std::to_string(options.seed) + "（每个文件推理前重置）", 3);
		}

		if (!batch) {
			// —— 单文件（行为与改造前一致）——
			push_line("[audit] 开始推理：音高 " + std::to_string(options.pitch) + " 半音 · f0 "
					+ pipeline_options.f0_method + " · 索引率 " + std::to_string(options.index_rate)
					+ " · 保护 " + std::to_string(options.protect)
					+ " · RMS 混合 " + std::to_string(options.rms_mix),
				3);
			const float seconds = process_one(options.input_wav, options.output_wav, 0.58F, 0.40F);
			outcome.ok = true;
			outcome.out_path = options.output_wav;
			outcome.audio_seconds = seconds;
			outcome.batch_total = 1;
			outcome.batch_ok = 1;
			outcome.out_paths.push_back(options.output_wav);
			push_line("完成：" + options.output_wav, 5);
		} else {
			// —— 目录批处理（模型只加载一次；失败不中断整批）——
			const auto jobs = collect_batch_jobs(options);
			outcome.batch = true;
			outcome.batch_total = static_cast<int>(jobs.size());
			push_line("批量转换：" + std::to_string(jobs.size()) + " 个文件 → " + options.output_dir
					+ (options.recursive ? "（递归子目录）" : "")
					+ (options.overwrite ? "，覆盖已存在" : "，跳过已存在"),
				1);
			push_line("[audit] 开始推理：音高 " + std::to_string(options.pitch) + " 半音 · f0 "
					+ pipeline_options.f0_method + " · 索引率 " + std::to_string(options.index_rate)
					+ " · 保护 " + std::to_string(options.protect)
					+ " · RMS 混合 " + std::to_string(options.rms_mix),
				3);
			const std::size_t total = jobs.size();
			for (std::size_t i = 0; i < total; ++i) {
				if (cancelled()) throw Cancelled{};
				const BatchJob& job = jobs[i];
				const std::string prefix =
					"(" + std::to_string(i + 1) + "/" + std::to_string(total) + ") ";
				const float base = 0.58F + 0.40F * static_cast<float>(i) / static_cast<float>(total);
				const float span = 0.40F / static_cast<float>(total);
				if (!options.overwrite && path_exists(job.output)) {
					++outcome.batch_skipped;
					push_line(prefix + "跳过（输出已存在）：" + job.output, 3);
				} else {
					try {
						std::error_code identity_error;
						if (std::filesystem::equivalent(to_path(job.input), to_path(job.output), identity_error))
							throw std::runtime_error("输出路径指向输入音频，请选择其他输出目录");
						const float seconds = process_one(job.input, job.output, base, span);
						++outcome.batch_ok;
						outcome.audio_seconds += seconds;
						outcome.out_paths.push_back(job.output);
						if (outcome.out_path.empty()) outcome.out_path = job.output;
						push_line(prefix + "完成：" + path_filename(job.input) + " → " + job.output, 0);
					} catch (const std::exception& error) {
						++outcome.batch_failed;
						outcome.failures.push_back(job.input + "：" + error.what());
						push_line(prefix + "失败：" + job.input + "：" + error.what(), 4);
					}
				}
				push_progress(0.58F + 0.40F * static_cast<float>(i + 1) / static_cast<float>(total),
					"批量转换 " + std::to_string(i + 1) + "/" + std::to_string(total));
				if (total >= 10 && (i + 1) % std::max<std::size_t>(1, total / 10) == 0) {
					push_line("进度 " + std::to_string(i + 1) + "/" + std::to_string(total)
							+ "：成功 " + std::to_string(outcome.batch_ok) + "，跳过 "
							+ std::to_string(outcome.batch_skipped) + "，失败 "
							+ std::to_string(outcome.batch_failed),
						1);
				}
			}
			{
				char line[192];
				std::snprintf(line, sizeof(line), "汇总：共 %d 个文件，成功 %d，跳过 %d，失败 %d",
					outcome.batch_total, outcome.batch_ok, outcome.batch_skipped, outcome.batch_failed);
				push_line(line, outcome.batch_failed == 0 ? 5 : 4);
			}
			outcome.ok = outcome.batch_failed == 0;
		}

		push_progress(1.0F, "完成");
		finish();
	} catch (const Cancelled&) {
		outcome.cancelled = true;
		finish();
	} catch (const std::exception& error) {
		fail(error.what());
	} catch (...) {
		fail("未知异常");
	}
}

std::vector<RvcLogLine> RvcRunner::drain_lines() {
	std::lock_guard<std::mutex> lock(mutex_);
	std::vector<RvcLogLine> out;
	out.swap(lines_);
	return out;
}

bool RvcRunner::take_progress(RvcProgress& out) {
	std::lock_guard<std::mutex> lock(mutex_);
	if (!has_progress_) return false;
	out = progress_;
	has_progress_ = false;
	return true;
}

bool RvcRunner::take_outcome(RvcOutcome& out) {
	{
		std::lock_guard<std::mutex> lock(mutex_);
		if (!has_outcome_) return false;
		out = std::move(outcome_);
		has_outcome_ = false;
	}
	if (thread_.joinable()) thread_.join();
	return true;
}

void RvcRunner::push_line(std::string text, int level) {
	std::lock_guard<std::mutex> lock(mutex_);
	lines_.push_back(RvcLogLine{std::move(text), level});
	while (lines_.size() > 200) lines_.erase(lines_.begin());
}

void RvcRunner::push_progress(float fraction, std::string stage) {
	std::lock_guard<std::mutex> lock(mutex_);
	progress_.fraction = std::clamp(fraction, 0.0F, 1.0F);
	progress_.stage = std::move(stage);
	has_progress_ = true;
}

// ============================================================================
// RvcModelToolRunner（merge / extract-small，产物与 CLI 完全一致）
// ============================================================================

const char* model_tool_name(RvcModelToolKind kind) {
	switch (kind) {
		case RvcModelToolKind::Merge: return "模型融合";
		case RvcModelToolKind::ExtractSmall: return "提取小模型";
		case RvcModelToolKind::ShowInfo: return "查看模型信息";
		case RvcModelToolKind::ChangeInfo: return "修改模型说明";
	}
	return "模型工具";
}

namespace {

std::optional<int64_t> parse_sample_rate_option(const std::string& text) {
	if (text.empty()) return std::nullopt;
	if (text == "32k" || text == "32000") return 32000;
	if (text == "40k" || text == "40000") return 40000;
	if (text == "48k" || text == "48000") return 48000;
	return std::nullopt;
}

} // namespace

RvcModelToolRunner::~RvcModelToolRunner() {
	stop_.request_stop();
	if (thread_.joinable()) thread_.join();
}

bool RvcModelToolRunner::start(RvcModelToolOptions options) {
	if (running_.load(std::memory_order_acquire)) return false;
	if (thread_.joinable()) thread_.join();
	{
		std::lock_guard<std::mutex> lock(mutex_);
		lines_.clear();
		has_progress_ = false;
		has_outcome_ = false;
		progress_ = RvcProgress{};
		outcome_ = RvcModelToolOutcome{};
	}
	stop_ = std::stop_source{};
	running_.store(true, std::memory_order_release);
	thread_ = std::thread([this, opts = std::move(options)]() mutable {
		run(std::move(opts), stop_.get_token());
	});
	return true;
}

void RvcModelToolRunner::cancel() {
	stop_.request_stop();   // 空闲时无副作用；融合/提取在阶段边界检查
}

void RvcModelToolRunner::run(RvcModelToolOptions options, std::stop_token token) {
	const auto started = Clock::now();
	RvcModelToolOutcome outcome;
	auto cancelled = [&] { return token.stop_requested(); };
	auto fail = [&](std::string message) {
		outcome.ok = false;
		outcome.error = std::move(message);
		outcome.elapsed_seconds = seconds_since(started);
		push_line(std::string("模型工具失败：") + outcome.error, 4);
		{
			std::lock_guard<std::mutex> lock(mutex_);
			outcome_ = outcome;
			has_outcome_ = true;
		}
		running_.store(false, std::memory_order_release);
	};

	try {
		const std::string tool = model_tool_name(options.kind);
		// —— 参数校验（默认拒绝覆盖已存在输出，与 CLI 一致）——
		if (options.model_a.empty() || !path_exists(options.model_a)) {
			throw std::runtime_error("模型 A 不存在：" + options.model_a);
		}
		if (options.kind == RvcModelToolKind::Merge) {
			if (options.model_b.empty() || !path_exists(options.model_b)) {
				throw std::runtime_error("模型 B 不存在：" + options.model_b);
			}
			if (!(options.alpha >= 0.0 && options.alpha <= 1.0)) {
				throw std::runtime_error("alpha 必须在 0..1（实际 " + std::to_string(options.alpha) + "）");
			}
		}
		if (options.kind != RvcModelToolKind::ShowInfo) {
			if (options.output.empty()) {
				throw std::runtime_error("输出路径为空");
			}
			if (path_exists(options.output) && !options.force) {
				throw std::runtime_error("输出已存在：" + options.output
						+ "（勾选「覆盖已存在文件」后再执行）");
			}
			const std::string out_parent = path_parent(options.output);
			if (!out_parent.empty()) ensure_directory(out_parent);
		}

		if (cancelled()) throw std::runtime_error("已取消");

		if (options.kind == RvcModelToolKind::Merge) {
			push_line(tool + "：A=" + options.model_a, 1);
			push_line(tool + "：B=" + options.model_b, 1);
			push_progress(0.15F, "读取模型 A");
			if (cancelled()) throw std::runtime_error("已取消");
			push_progress(0.40F, "读取模型 B");
			rvc::io::MergeOptions merge_options;
			merge_options.alpha = options.alpha;
			if (!options.version.empty()) merge_options.version = options.version;
			if (!options.sr.empty()) {
				if (const auto sr = parse_sample_rate_option(options.sr)) merge_options.sr = *sr;
			}
			if (options.f0 == 0 || options.f0 == 1) merge_options.f0 = options.f0;
			merge_options.info = options.info;
			merge_options.force = true;   // 已在上方做「默认拒绝」判断
			push_progress(0.65F, "融合权重并写盘");
			auto merged = rvc::io::merge_models(to_path(options.model_a), to_path(options.model_b),
				to_path(options.output), merge_options);
			if (!merged) throw std::runtime_error("模型融合失败：" + merged.error());
		} else if (options.kind == RvcModelToolKind::ExtractSmall) {
			push_line(tool + "：源模型=" + options.model_a, 1);
			push_progress(0.25F, "读取训练检查点");
			if (cancelled()) throw std::runtime_error("已取消");
			rvc::io::ExtractOptions extract_options;
			if (!options.version.empty()) extract_options.version = options.version;
			if (auto sr = parse_sample_rate_option(options.sr)) extract_options.sr = *sr;
			if (options.f0 == 0 || options.f0 == 1) extract_options.f0 = options.f0;
			if (!options.info.empty()) extract_options.info = options.info;
			extract_options.half = options.half;
			extract_options.force = true;   // 已在上方做「默认拒绝」判断
			push_progress(0.60F, "提取小模型并写盘");
			auto extracted = rvc::io::extract_small_model(to_path(options.model_a),
				to_path(options.output), extract_options);
			if (!extracted) throw std::runtime_error("提取小模型失败：" + extracted.error());
		} else if (options.kind == RvcModelToolKind::ChangeInfo) {
			push_progress(0.25F, "修改说明并写入检查点");
			auto changed = rvc::io::change_model_info(to_path(options.model_a),
				to_path(options.output), std::move(options.info), options.force);
			if (!changed) throw std::runtime_error(changed.error());
		}

		if (cancelled()) throw std::runtime_error("已取消");
		std::string summary;
		if (options.kind == RvcModelToolKind::ShowInfo || options.kind == RvcModelToolKind::ChangeInfo) {
			push_progress(0.92F, "读取模型信息");
			auto info = rvc::io::show_model_info(to_path(options.output.empty() ? options.model_a : options.output));
			if (!info) throw std::runtime_error(info.error());
			summary = std::move(*info);
		} else {
			push_progress(0.92F, "校验产物");
			auto meta = rvc::io::load_model_weights(to_path(options.output));
			if (!meta) throw std::runtime_error("产物校验失败：" + meta.error());
			summary = "产物：" + options.output + "（权重 " + std::to_string(meta->weight.size()) + " 个";
			if (meta->version) summary += "，version=" + *meta->version;
			if (meta->sr) summary += "，sr=" + std::to_string(*meta->sr);
			if (meta->f0) summary += "，f0=" + std::to_string(*meta->f0);
			summary += "）";
		}
		std::istringstream details(summary);
		for (std::string line; std::getline(details, line);) push_line(line, 5);
		const std::string& result_path = options.output.empty() ? options.model_a : options.output;
		push_line(std::string("[audit] ") + tool + " 完成：" + result_path, 3);

		outcome.ok = true;
		outcome.out_path = result_path;
		outcome.summary = summary;
		outcome.elapsed_seconds = seconds_since(started);
		push_progress(1.0F, "完成");
		{
			std::lock_guard<std::mutex> lock(mutex_);
			outcome_ = outcome;
			has_outcome_ = true;
		}
		running_.store(false, std::memory_order_release);
	} catch (const std::exception& error) {
		fail(error.what());
	} catch (...) {
		fail("未知异常");
	}
}

std::vector<RvcLogLine> RvcModelToolRunner::drain_lines() {
	std::lock_guard<std::mutex> lock(mutex_);
	std::vector<RvcLogLine> out;
	out.swap(lines_);
	return out;
}

bool RvcModelToolRunner::take_progress(RvcProgress& out) {
	std::lock_guard<std::mutex> lock(mutex_);
	if (!has_progress_) return false;
	out = progress_;
	has_progress_ = false;
	return true;
}

bool RvcModelToolRunner::take_outcome(RvcModelToolOutcome& out) {
	{
		std::lock_guard<std::mutex> lock(mutex_);
		if (!has_outcome_) return false;
		out = std::move(outcome_);
		has_outcome_ = false;
	}
	if (thread_.joinable()) thread_.join();
	return true;
}

void RvcModelToolRunner::push_line(std::string text, int level) {
	std::lock_guard<std::mutex> lock(mutex_);
	lines_.push_back(RvcLogLine{std::move(text), level});
	while (lines_.size() > 200) lines_.erase(lines_.begin());
}

void RvcModelToolRunner::push_progress(float fraction, std::string stage) {
	std::lock_guard<std::mutex> lock(mutex_);
	progress_.fraction = std::clamp(fraction, 0.0F, 1.0F);
	progress_.stage = std::move(stage);
	has_progress_ = true;
}

} // namespace voc
