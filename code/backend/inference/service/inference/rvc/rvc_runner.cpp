import std;
import voc.inference.service.runtime;
import voc.inference.service.rvc;
import voc.inference.service.rvc.gpu_abi;
import voc.inference.service.rvc.rules;
import voc.tasks.job;

namespace {

std::string utf8_path_text(const std::filesystem::path& path) {
	const auto text = path.generic_u8string();
	return std::string(reinterpret_cast<const char*>(text.data()), text.size());
}

std::string join_names(const std::vector<const char*>& names) {
	std::string joined;
	for (const char* name : names) {
		if (name == nullptr) continue;
		if (!joined.empty()) joined += ", ";
		joined += name;
	}
	return joined;
}

// RVC GPU 插件绑定（R01）：先走统一运行时握手 open_engine(VOC_INFERENCE_RVC)，再校验 RVC 自身的
// 接口版本导出与 _v2 入口，全部通过后才允许调用转换；任何不兼容都在调用转换/打开设备之前返回
// 明确错误。缺失插件可补齐后重试，已经载入的 Torch DLL 由运行时固定，更换版本须重启。
VocRvcGpuConvertV2Fn load_rvc_gpu_convert_v2(std::string& error) {
	static std::mutex mutex;
	static VocRvcGpuConvertV2Fn cached = nullptr;
	static voc::gpu::RuntimeLibrary pinned;
	std::lock_guard<std::mutex> lock(mutex);
	error.clear();
	if (cached != nullptr) return cached;
	auto library = voc::gpu::RuntimeLibrary::open_engine(VOC_INFERENCE_RVC);
	if (!library) {
		const std::string detail = voc::inference::describe(voc::gpu::last_load_diagnostic());
		error = "无法加载 RVC GPU 推理插件 voc_torch_gpu.dll：" +
			(detail.empty() ? std::string("加载失败（未提供诊断）") : detail);
		return nullptr;
	}
	const std::string module_path = utf8_path_text(library.path());
	const auto version = library.symbol<VocRvcGpuApiVersionFn>("voc_rvc_gpu_api_version");
	const auto convert = library.symbol<VocRvcGpuConvertV2Fn>("voc_rvc_gpu_convert_v2");
	std::vector<const char*> missing;
	if (version == nullptr) missing.push_back("voc_rvc_gpu_api_version");
	if (convert == nullptr) missing.push_back("voc_rvc_gpu_convert_v2");
	if (!missing.empty()) {
		voc::gpu::detail::record_missing_exports(library, missing);
		error = "RVC GPU 插件接口不兼容：" + module_path + " 缺少导出 " + join_names(missing) +
			"（插件过旧或不是 RVC 推理插件），请退出程序，更换与主程序同版本的插件后重启";
		return nullptr;
	}
	const std::uint32_t plugin_version = version(VOC_RVC_GPU_API_VERSION);
	if (plugin_version != VOC_RVC_GPU_API_VERSION) {
		error = "RVC GPU 插件接口版本不兼容：模块 " + module_path + " 报告版本 " +
			std::to_string(plugin_version) + "，主程序要求版本 " +
			std::to_string(VOC_RVC_GPU_API_VERSION) + "，请退出程序，更换与主程序同版本的插件后重启";
		return nullptr;
	}
	pinned = std::move(library);
	cached = convert;
	return cached;
}

} // namespace

namespace voc {

namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
	return std::chrono::duration<double>(Clock::now() - start).count();
}

// 领域事件/富结果适配。tasks::Job 是线程、单活动槽、取消与终态的单一真源；
// 这里只保留日志、最新进度与 RvcOutcome，供工作流轮询。
struct RvcRunnerEventSink {
	mutable std::mutex mutex;
	std::vector<RvcLogLine> lines;
	RvcProgress progress;
	bool has_progress = false;
	std::optional<RvcOutcome> outcome;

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

	void publish_outcome(RvcOutcome value) {
		std::lock_guard lock(mutex);
		outcome = std::move(value);
	}

	bool pending_outcome() const {
		std::lock_guard lock(mutex);
		return outcome.has_value();
	}
};

// 一次转换工作项。失败/取消先写入领域结果，再由 Job 记为 Failed/Cancelled；
// 成功返回正常终态。所有早退路径都会发布 RvcOutcome（旧实现的 finish 语义）。
RvcOutcome run_conversion_job(RvcOptions options, const tasks::JobContext& job_context,
							  RvcRunnerEventSink& events, RvcConversionSession& session) {
	const auto started = Clock::now();
	RvcOutcome outcome;
	auto finish = [&]() -> RvcOutcome {
		outcome.elapsed_seconds = seconds_since(started);
		return std::move(outcome);
	};
	auto fail = [&](std::string message) {
		outcome.ok = false;
		outcome.device.clear();   // 失败结果不得残留任何旧设备/猜测设备
		outcome.error = std::move(message);
		events.push_line("RVC 失败：" + outcome.error, 4);
	};
	const std::stop_token token = job_context.stop;

	if ((options.use_cuda || options.automatic_device) && !options.use_directml) {
		std::string binding_error;
		VocRvcGpuConvertV2Fn convert = load_rvc_gpu_convert_v2(binding_error);
		if (convert == nullptr) {
			const std::string reason = binding_error.empty()
				? std::string("RVC GPU 插件不可用（未提供诊断）") : binding_error;
			if (options.use_cuda && !options.automatic_device) {
				fail("显式 CUDA 请求无法加载 RVC GPU 推理插件：" + reason);
				return finish();
			}
			// 只有 automatic_device（Auto）允许回退内置 CPU 会话；回退原因写清（含接口不兼容/缺导出/版本不等）。
			events.push_line("RVC GPU 插件不可用，按自动设备策略回退内置 CPU 会话：" + reason, 3);
		} else {
			events.push_line("[GPU] 使用运行时模块 voc_torch_gpu.dll", 0);
			struct CallbackContext {
				RvcRunnerEventSink* events = nullptr;
				const tasks::JobContext* job = nullptr;
				std::stop_token token;
				std::vector<RvcGpuItemResult>* items = nullptr;
			};
			std::vector<RvcGpuItemResult> items;
			CallbackContext context{&events, &job_context, token, &items};
			const auto log_callback = [](void* user, const char* text, int level) {
				auto* ctx = static_cast<CallbackContext*>(user);
				ctx->events->push_line(text == nullptr ? "" : text, level);
			};
			const auto progress_callback = [](void* user, float fraction, const char* stage) {
				auto* ctx = static_cast<CallbackContext*>(user);
				ctx->events->push_progress(fraction, stage == nullptr ? "" : stage, *ctx->job);
			};
			const auto cancel_callback = [](void* user) -> int {
				return static_cast<CallbackContext*>(user)->token.stop_requested() ? 1 : 0;
			};
			// R04：逐项回调在宿主侧收集为 RvcOutcome.out_paths/failures 与计数（跳过项不产生新产物）。
			const auto item_callback = [](void* user, std::size_t index, const char* input, const char* output,
										  int status, const char* error_text) {
				auto* ctx = static_cast<CallbackContext*>(user);
				RvcGpuItemResult item;
				item.index = index;
				item.input = input == nullptr ? std::string() : std::string(input);
				item.output = output == nullptr ? std::string() : std::string(output);
				item.status = status;
				item.error = error_text == nullptr ? std::string() : std::string(error_text);
				ctx->items->push_back(std::move(item));
			};
			// R01/R04：组装完整 v2 请求（单文件同样走 _v2）；批量/复现参数逐字段传递，不再当单文件送入插件。
			std::vector<const char*> input_file_ptrs;
			input_file_ptrs.reserve(options.input_files.size());
			for (const auto& file : options.input_files) input_file_ptrs.push_back(file.c_str());
			VocRvcGpuOptionsV2 gpu_options{};
			fill_rvc_gpu_request(options, gpu_options, VOC_RVC_GPU_API_VERSION,
				input_file_ptrs.empty() ? nullptr : input_file_ptrs.data(), input_file_ptrs.size());
			char gpu_error[1024]{};
			char gpu_out[2048]{};
			char gpu_device[128]{};
			float gpu_audio_seconds = 0.0F;
			double gpu_elapsed = 0.0;
			VocRvcGpuBatchSummary gpu_summary{};
			const int plugin_ok = convert(&gpu_options, &context, log_callback, progress_callback, cancel_callback,
				item_callback, gpu_error, static_cast<int>(sizeof(gpu_error)), gpu_out,
				static_cast<int>(sizeof(gpu_out)), &gpu_audio_seconds, &gpu_elapsed, gpu_device,
				static_cast<int>(sizeof(gpu_device)), &gpu_summary);

			RvcOutcome plugin_outcome;
			apply_rvc_gpu_summary(gpu_summary, plugin_outcome);
			plugin_outcome.out_path = gpu_out;
			plugin_outcome.audio_seconds = gpu_audio_seconds;
			if (!plugin_ok && plugin_outcome.batch && plugin_outcome.batch_ok > 0) {
				const auto device = rvc_plugin_device_result(true, gpu_device);
				if (device.accepted) plugin_outcome.device = device.device;
				else events.push_line(device.error, 4);
			}
			if (plugin_ok != 0) {
				// 插件回报的是会话真实执行设备（cpu / cuda:N / directml:N）；批量全部跳过时为空，
				// 保持为空不伪造；非法非空值不猜测、不伪报。
				const RvcPluginDeviceResult device_result = rvc_plugin_device_result(true, gpu_device);
				if (!device_result.accepted) {
					fail(device_result.error);
					return finish();
				}
				plugin_outcome.ok = true;
				plugin_outcome.device = device_result.device;
				if (plugin_outcome.batch) {
					apply_rvc_gpu_items(items, plugin_outcome);
					if (plugin_outcome.out_path.empty() && !plugin_outcome.out_paths.empty()) {
						plugin_outcome.out_path = plugin_outcome.out_paths.front();
					}
				} else {
					if (plugin_outcome.batch_total == 0) plugin_outcome.batch_total = 1;
					if (plugin_outcome.batch_ok == 0) plugin_outcome.batch_ok = 1;
					if (!plugin_outcome.out_path.empty()) plugin_outcome.out_paths.push_back(plugin_outcome.out_path);
				}
				plugin_outcome.error.clear();
				plugin_outcome.cancelled = false;
				outcome = std::move(plugin_outcome);
				return finish();
			}

			const std::string gpu_failure = gpu_error[0] != '\0'
				? std::string(gpu_error) : std::string("RVC GPU 插件执行失败（未提供错误详情）");
			if (plugin_outcome.cancelled || job_context.stop.stop_requested()) {
				outcome = std::move(plugin_outcome);
				outcome.ok = false;
				outcome.cancelled = true;
				outcome.error = "已取消";
				if (outcome.batch) apply_rvc_gpu_items(items, outcome);
				return finish();
			}
			if (plugin_outcome.batch) {
				// 插件已实际执行批量（部分或全部失败）：计数、产物与失败明细原样回传，
				// 不再按“插件不可用”回退内置 CPU 重跑整批（避免重复写入与覆盖已成功产物）。
				outcome = std::move(plugin_outcome);
				outcome.ok = false;
				outcome.cancelled = false;
				apply_rvc_gpu_items(items, outcome);
				if (outcome.out_path.empty() && !outcome.out_paths.empty()) {
					outcome.out_path = outcome.out_paths.front();
				}
				if (outcome.error.empty()) {
					outcome.error = "批量转换失败：成功 " + std::to_string(outcome.batch_ok) +
						"，跳过 " + std::to_string(outcome.batch_skipped) +
						"，失败 " + std::to_string(outcome.batch_failed);
				}
				return finish();
			}
			if (!options.automatic_device) {
				fail(gpu_failure);
				return finish();
			}
			// Auto：插件已加载但单文件执行失败，沿用既有语义回退内置 CPU 会话（完整 options）。
			events.push_line("RVC GPU 插件执行失败，按自动设备策略回退内置 CPU 会话：" + gpu_failure, 3);
		}
	}

	// Precision is carried entirely by RvcOptions (fp16_mode / legacy use_fp16);
	// the request is self-contained and does not consult process-wide state.
	outcome = session.run(std::move(options), {
		.log = [&events](const std::string& message, int level) { events.push_line(message, level); },
		.progress = [&events, &job_context](float fraction, const std::string& stage) {
			events.push_progress(fraction, stage, job_context);
		},
		.cancelled = [&job_context] { return job_context.stop.stop_requested(); },
	});
	return finish();
}

} // namespace

struct RvcRunner::Impl {
	std::shared_ptr<RvcRunnerEventSink> events = std::make_shared<RvcRunnerEventSink>();
	std::shared_ptr<RvcConversionSession> session = std::make_shared<RvcConversionSession>();
	// 声明在最后：析构先取消并汇合 worker，再释放事件/会话。
	tasks::Job<std::monostate> job;
	// 仅串行化 start() 的“检查-清空事件-提交”，不是生命周期状态镜像。
	mutable std::mutex start_mutex;

	bool busy() const { return job.running() || events->pending_outcome(); }
};

RvcRunner::RvcRunner() : impl_(std::make_unique<Impl>()) {}

RvcRunner::~RvcRunner() = default;

void RvcRunner::set_completion_signal(std::move_only_function<void() noexcept> signal) {
    impl_->job.set_completion_signal(std::move(signal));
}


bool RvcRunner::unload_model() {
	if (impl_->busy()) return false;
	impl_->session->clear();
	return true;
}

bool RvcRunner::start(RvcOptions options) {
	std::lock_guard start_lock(impl_->start_mutex);
	if (impl_->job.running()) return false;
	const auto events = impl_->events;
	const auto session = impl_->session;
	events->reset();
	return impl_->job.start([events, session, opts = std::move(options)](tasks::JobContext context) mutable {
		RvcOutcome outcome = run_conversion_job(std::move(opts), context, *events, *session);
		if (!outcome.ok) {
			const bool cancelled = outcome.cancelled;
			const std::string error = outcome.error;
			events->publish_outcome(std::move(outcome));
			throw std::runtime_error(cancelled ? "已取消" : (error.empty() ? "RVC 失败" : error));
		}
		events->publish_outcome(std::move(outcome));
		return std::monostate{};
	});
}

void RvcRunner::cancel() {
	impl_->job.cancel();   // 空闲时无副作用；run 在阶段边界（含 GPU 插件取消回调）检查
}

bool RvcRunner::running() const {
	return impl_->job.running();
}

bool RvcRunner::busy() const {
	return impl_->busy();
}

std::vector<RvcLogLine> RvcRunner::drain_lines() {
	std::lock_guard lock(impl_->events->mutex);
	std::vector<RvcLogLine> out;
	out.swap(impl_->events->lines);
	return out;
}

bool RvcRunner::take_progress(RvcProgress& out) {
	std::lock_guard lock(impl_->events->mutex);
	if (!impl_->events->has_progress) return false;
	out = impl_->events->progress;
	impl_->events->has_progress = false;
	return true;
}

bool RvcRunner::take_outcome(RvcOutcome& out) {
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
