#include "lib/inference/service/detail/runtime_library.h"
#include "lib/inference/service/rvc/rvc_runner.h"
#include "lib/inference/service/rvc/conversion_session.h"

#include "lib/foundation/paths/fsutil.h"
#include "lib/foundation/text/text.h"

#include "lib/inference/service/rvc/gpu_abi/rvc_gpu_api.h"

#include "rvc/io/checkpoint.hpp"
#include "rvc/io/model_tools.hpp"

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
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using RvcGpuConvertFn = VocRvcGpuConvertFn;

struct ConversionAbi {
    using Function = RvcGpuConvertFn;
    static constexpr auto backend = VOC_INFERENCE_RVC;
    static constexpr auto variable = L"VOC_RVC_GPU_DLL";
    static constexpr auto file = L"rvc_gpu.dll";
    static constexpr auto name = "voc_rvc_gpu_convert";
};

RvcGpuConvertFn load_rvc_gpu_convert() { return voc::gpu::entry<ConversionAbi>(); }

} // namespace

namespace voc {

namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
	return std::chrono::duration<double>(Clock::now() - start).count();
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

RvcRunner::RvcRunner() : session_(std::make_unique<RvcConversionSession>()) {}

RvcRunner::~RvcRunner() {
	stop_.request_stop();
	if (thread_.joinable()) thread_.join();
}

bool RvcRunner::unload_model() {
	if (busy()) return false;
	session_->clear();
	return true;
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
	const auto started = Clock::now();
	RvcOutcome outcome;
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

    options.use_fp16 = options.use_fp16 || rvc_fp16_preference();
    outcome = session_->run(std::move(options), {
        .log = [this](const std::string& message, int level) { push_line(message, level); },
        .progress = [this](float fraction, const std::string& stage) { push_progress(fraction, stage); },
        .cancelled = [token] { return token.stop_requested(); },
    });
    finish();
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
