module voc.inference.service.rvc.model_tools;
import std;
import voc.inference.service.rvc;
import voc.inference.service.rvc.rules;
import voc.rvc.model_tools.backend;
import voc.foundation.paths;
import voc.tasks.job;

extern "C++" {
namespace voc {

namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
	return std::chrono::duration<double>(Clock::now() - start).count();
}

// 领域事件/富结果适配。tasks::Job 是线程、单活动槽、取消与终态的单一真源；
// 这里只保留日志、最新进度与 RvcModelToolOutcome，供工作流轮询。
struct RvcModelToolEventSink {
	mutable std::mutex mutex;
	std::vector<RvcLogLine> lines;
	RvcProgress progress;
	bool has_progress = false;
	std::optional<RvcModelToolOutcome> outcome;

	void reset() {
		std::lock_guard lock(mutex);
		lines.clear();
		has_progress = false;
		progress = RvcProgress{};
		outcome.reset();
	}

	void push_line(std::string text, int level) {
		std::lock_guard lock(mutex);
		lines.push_back(RvcLogLine{std::move(text), level});
		while (lines.size() > 200) lines.erase(lines.begin());
	}

	void push_progress(float fraction, std::string stage, const tasks::JobContext& context) {
		const float clamped = std::clamp(fraction, 0.0F, 1.0F);
		std::string reported_stage = stage;
		{
			std::lock_guard lock(mutex);
			progress.fraction = clamped;
			progress.stage = std::move(stage);
			has_progress = true;
		}
		context.report(static_cast<double>(clamped), std::move(reported_stage));
	}

	void publish_outcome(RvcModelToolOutcome value) {
		std::lock_guard lock(mutex);
		outcome = std::move(value);
	}

	bool pending_outcome() const {
		std::lock_guard lock(mutex);
		return outcome.has_value();
	}
};

// 把服务层模型工具选项映射为后端纯请求（可选覆盖只在显式指定时写入）。
rvc_model_tools::ToolRequest make_backend_request(const RvcModelToolOptions& options,
													  rvc_model_tools::ToolKind kind, std::stop_token stop) {
	rvc_model_tools::ToolRequest request;
	request.kind = kind;
	request.model_a = options.model_a;
	request.model_b = options.model_b;
	request.output = options.output;
	request.info = options.info;
	request.alpha = options.alpha;
	if (!options.version.empty()) request.version = options.version;
	request.sample_rate = parse_rvc_sample_rate_option(options.sr);
	request.f0 = rvc_f0_override_option(options.f0);
	request.half = options.half;
	request.force = options.force;
	request.stop = stop;
	return request;
}

// 写盘前可取消。成功提交后以磁盘结果为准，迟到的取消不隐藏产物。
// 领域结果先写入 EventSink，再由 Job 发布终态。
bool run_model_tool_job(RvcModelToolOptions options, const tasks::JobContext& job_context,
                        RvcModelToolEventSink& events) {
	const auto started = Clock::now();
	RvcModelToolOutcome outcome;
	auto stop_before_commit = [&] {
		if (!job_context.stop.stop_requested()) return false;
		outcome.cancelled = true;
		outcome.elapsed_seconds = seconds_since(started);
		events.publish_outcome(outcome);
		return true;
	};
	auto fail = [&](std::string message) {
		outcome.ok = false;
		outcome.error = outcome.out_path.empty() ? std::move(message) : "文件已写入 " + outcome.out_path + "，" + message;
		outcome.elapsed_seconds = seconds_since(started);
		events.push_line(std::string("模型工具失败：") + outcome.error, 4);
		events.publish_outcome(outcome);
	};

	try {
		if (stop_before_commit()) return false;
		const std::string tool = model_tool_name(options.kind);
		// —— 参数校验（默认拒绝覆盖已存在输出，与 CLI 一致）——
		if (options.model_a.empty() || !path_exists(options.model_a)) {
			throw std::runtime_error("模型 A 不存在：" + options.model_a);
		}
		if (options.kind == RvcModelToolKind::Merge) {
			if (options.model_b.empty() || !path_exists(options.model_b)) {
				throw std::runtime_error("模型 B 不存在：" + options.model_b);
			}
			if (!rvc_merge_alpha_valid(options.alpha)) {
				throw std::runtime_error("alpha 必须在 0..1（实际 " + std::to_string(options.alpha) + "）");
			}
		}
		if (options.kind != RvcModelToolKind::ShowInfo) {
			if (options.output.empty()) {
				throw std::runtime_error("输出路径为空");
			}
			if (rvc_output_conflict(path_exists(options.output), options.force)) {
				throw std::runtime_error("输出已存在：" + options.output
						+ "（勾选「覆盖已存在文件」后再执行）");
			}
			const std::string out_parent = path_parent(options.output);
			if (!out_parent.empty()) ensure_directory(out_parent);
		}

		if (stop_before_commit()) return false;

		if (options.kind == RvcModelToolKind::Merge) {
			events.push_line(tool + "：A=" + options.model_a, 1);
			events.push_line(tool + "：B=" + options.model_b, 1);
			events.push_progress(0.15F, "读取模型 A", job_context);
			if (stop_before_commit()) return false;
			events.push_progress(0.40F, "读取模型 B", job_context);
			events.push_progress(0.65F, "融合权重并写盘", job_context);
			if (stop_before_commit()) return false;
			auto merged = rvc_model_tools::execute_model_tool(
				make_backend_request(options, rvc_model_tools::ToolKind::Merge, job_context.stop));
			if (!merged && stop_before_commit()) return false;
			if (!merged) throw std::runtime_error("模型融合失败：" + merged.error());
		} else if (options.kind == RvcModelToolKind::ExtractSmall) {
			events.push_line(tool + "：源模型=" + options.model_a, 1);
			events.push_progress(0.25F, "读取训练检查点", job_context);
			if (stop_before_commit()) return false;
			events.push_progress(0.60F, "提取小模型并写盘", job_context);
			if (stop_before_commit()) return false;
			auto extracted = rvc_model_tools::execute_model_tool(
				make_backend_request(options, rvc_model_tools::ToolKind::ExtractSmall, job_context.stop));
			if (!extracted && stop_before_commit()) return false;
			if (!extracted) throw std::runtime_error("提取小模型失败：" + extracted.error());
		} else if (options.kind == RvcModelToolKind::ChangeInfo) {
			events.push_progress(0.25F, "修改说明并写入检查点", job_context);
			if (stop_before_commit()) return false;
			auto changed = rvc_model_tools::execute_model_tool(
				make_backend_request(options, rvc_model_tools::ToolKind::ChangeInfo, job_context.stop));
			if (!changed && stop_before_commit()) return false;
			if (!changed) throw std::runtime_error(changed.error());
		}

		const bool wrote = options.kind != RvcModelToolKind::ShowInfo;
		if (wrote) outcome.out_path = options.output;
		else if (stop_before_commit()) return false;
		std::string summary;
		if (options.kind == RvcModelToolKind::ShowInfo || options.kind == RvcModelToolKind::ChangeInfo) {
			events.push_progress(0.92F, "读取模型信息", job_context);
			auto info = rvc_model_tools::show_model_info(
				options.output.empty() ? options.model_a : options.output);
			if (!info) throw std::runtime_error(info.error());
			summary = std::move(*info);
		} else {
			events.push_progress(0.92F, "校验产物", job_context);
			auto meta = rvc_model_tools::inspect_model_artifact(options.output);
			if (!meta) throw std::runtime_error("产物校验失败：" + meta.error());
			summary = "产物：" + options.output + "（权重 " + std::to_string(meta->weight_count) + " 个";
			if (meta->version) summary += "，version=" + *meta->version;
			if (meta->sr) summary += "，sr=" + std::to_string(*meta->sr);
			if (meta->f0) summary += "，f0=" + std::to_string(*meta->f0);
			summary += "）";
		}
		if (!wrote && stop_before_commit()) return false;
		if (wrote && job_context.stop.stop_requested())
			summary += "\n写盘已完成，取消请求到达时产物已提交。";
		std::istringstream details(summary);
		for (std::string line; std::getline(details, line);) events.push_line(line, 5);
		const std::string result_path = options.output.empty() ? options.model_a : options.output;
		events.push_line(std::string("[audit] ") + tool + " 完成：" + result_path, 3);

		outcome.ok = true;
		outcome.out_path = result_path;
		outcome.summary = summary;
		outcome.elapsed_seconds = seconds_since(started);
		events.push_progress(1.0F, "完成", job_context);
		events.publish_outcome(outcome);
		return true;
	} catch (const std::exception& error) {
		fail(error.what());
		throw;
	} catch (...) {
		fail("未知异常");
		throw std::runtime_error("未知异常");
	}
}

} // namespace

// ============================================================================
// 模型说话人元数据
// ============================================================================

std::expected<RvcModelSpeakerInfo, std::string> inspect_rvc_model_speakers(const std::string& model_path) {
	if (model_path.empty()) return std::unexpected(std::string{"模型路径为空"});
	if (!path_exists(model_path)) return std::unexpected("模型不存在：" + model_path);
	auto metadata = rvc_model_tools::read_speaker_metadata(model_path);
	if (!metadata) return std::unexpected("读取模型失败：" + metadata.error());
	RvcModelSpeakerInfo info;
	info.speaker_count = metadata->speaker_count > 0 ? static_cast<int>(metadata->speaker_count) : 0;
	for (const auto& entry : metadata->speakers) {
		info.speakers.push_back(RvcSpeakerEntry{static_cast<int>(entry.id), entry.name});
	}
	return info;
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

struct RvcModelToolRunner::Impl {
	// 单活动槽/取消/终态由 Job 管理；events 只做领域事件与富结果适配。
	std::shared_ptr<RvcModelToolEventSink> events = std::make_shared<RvcModelToolEventSink>();
	tasks::Job<std::monostate> job;
	// 仅串行化 start() 的“检查-清空事件-提交”，不是生命周期状态镜像。
	mutable std::mutex start_mutex;

	bool busy() const {
		return job.running() || events->pending_outcome();
	}
};

RvcModelToolRunner::RvcModelToolRunner() : impl_(std::make_unique<Impl>()) {}

RvcModelToolRunner::~RvcModelToolRunner() = default;

void RvcModelToolRunner::set_completion_signal(std::move_only_function<void() noexcept> signal) {
	impl_->job.set_completion_signal(std::move(signal));
}

bool RvcModelToolRunner::start(RvcModelToolOptions options) {
	std::lock_guard start_lock(impl_->start_mutex);
	if (impl_->busy()) return false;
	const auto events = impl_->events;
	events->reset();
	return impl_->job.start([events, opts = std::move(options)](tasks::JobContext context) mutable {
		(void)run_model_tool_job(std::move(opts), context, *events);
		return std::monostate{};
	});
}

void RvcModelToolRunner::cancel() {
	impl_->job.cancel();   // 空闲时无副作用；融合/提取在阶段边界检查
}

bool RvcModelToolRunner::running() const {
	return impl_->job.running();
}

bool RvcModelToolRunner::busy() const {
	return impl_->busy();
}

std::vector<RvcLogLine> RvcModelToolRunner::drain_lines() {
	std::vector<RvcLogLine> out;
	{
		std::lock_guard lock(impl_->events->mutex);
		out.swap(impl_->events->lines);
	}
	return out;
}

bool RvcModelToolRunner::take_progress(RvcProgress& out) {
	std::lock_guard lock(impl_->events->mutex);
	if (!impl_->events->has_progress) return false;
	out = impl_->events->progress;
	impl_->events->has_progress = false;
	return true;
}

bool RvcModelToolRunner::take_outcome(RvcModelToolOutcome& out) {
    {
        std::lock_guard lock(impl_->events->mutex);
        if (!impl_->events->outcome) return false;
        out = std::move(*impl_->events->outcome);
        impl_->events->outcome.reset();
    }
    // 旧实现的 take_outcome 会 join 工作线程；Job 的终态紧随工作项返回发布，
    // 这里等到终态可见，保证返回后 running()/busy() 与外层观察一致。
    while (impl_->job.running()) std::this_thread::yield();
    return true;
}

} // namespace voc
}
