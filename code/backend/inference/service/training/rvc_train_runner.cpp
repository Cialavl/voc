#include <cctype>
#include <cmath>
#include <cstdlib>
#include <windows.h>
import std;
import voc.inference.service.runtime;
import voc.training.conversion.rvc;
import voc.training.conversion.rvc.gpu_abi.rvc_train_gpu_api;
import voc.training.service;
import voc.tasks.job;

import voc.foundation.paths;
import voc.foundation.text;

namespace {

std::string utf8_generic(const std::filesystem::path& path) {
    const auto text = path.generic_u8string();
    return std::string(reinterpret_cast<const char*>(text.data()), text.size());
}

// R13：结构化绑定结果。区分“被禁用 / 缺插件 / 版本握手失败 / 缺导出 / 无可用 CUDA 设备 / 可用”，
// 不再以“函数地址存在”代表 GPU 可用，也不匹配任何中文日志前缀。
struct RvcTrainingBinding {
    voc::gpu::RuntimeLibrary library;
    VocRvcTrainGpuRunV2Fn run_v2 = nullptr;
    VocRvcTrainGpuDevicesFn devices = nullptr;
    int api_version = 0;
    bool bound = false;
    std::string error;
};

struct BindingProbeFacts {
    bool disabled = false;
    bool plugin_present = false;
    bool api_version_ok = false;
    bool exports_ok = false;
    std::string detail;
    std::string module_path;
};

// 尝试打开 voc_torch_gpu.dll 并做一次版本/导出协商；失败不缓存，下次调用可重新报告原因。
RvcTrainingBinding bind_rvc_training(BindingProbeFacts& facts) {
    RvcTrainingBinding binding;
    facts = {};
    if (voc::gpu::disabled()) {
        facts.disabled = true;
        facts.detail = "VOC_DISABLE_GPU_MODULE 已禁用 GPU 插件";
        binding.error = facts.detail;
        return binding;
    }
    auto library = voc::gpu::RuntimeLibrary::open_engine(VOC_INFERENCE_RVC_TRAINING);
    if (!library) {
        const auto diagnostic = voc::gpu::last_load_diagnostic();
        facts.detail = voc::inference::describe(diagnostic);
        // 模块存在但公共握手/能力被拒绝 → 版本不兼容；其余（缺文件/加载失败等）→ 缺插件。
        if (diagnostic.kind == voc::inference::LoadFailure::MissingHandshake ||
            diagnostic.kind == voc::inference::LoadFailure::AbiOrCapabilityRejected) {
            facts.plugin_present = true;
        }
        binding.error = "无法加载 RVC CUDA 训练后端：" + facts.detail;
        return binding;
    }
    facts.plugin_present = true;
    facts.module_path = utf8_generic(library.path());
    // 1) 版本协商：缺少版本导出或版本不等于宿主常量 → 必须与主程序同版本重建。
    const auto version_fn = library.symbol<VocRvcTrainGpuVersionFn>("voc_rvc_train_gpu_api_version");
    if (version_fn == nullptr) {
        const char* missing_version_exports[] = {"voc_rvc_train_gpu_api_version", "voc_rvc_train_gpu_run_v2",
                                                 "voc_rvc_train_gpu_devices"};
        voc::gpu::detail::record_missing_exports(library, missing_version_exports);
        facts.detail = voc::inference::describe(voc::gpu::last_load_diagnostic());
        binding.error = "RVC CUDA 训练插件 " + facts.module_path +
                        " 缺少接口版本导出 voc_rvc_train_gpu_api_version，必须与主程序同版本重建（" +
                        facts.detail + "）";
        return binding;
    }
    const int api_version = version_fn();
    binding.api_version = api_version;
    facts.api_version_ok = api_version == VOC_RVC_TRAIN_GPU_API_VERSION;
    if (!facts.api_version_ok) {
        facts.detail = "插件报告版本 " + std::to_string(api_version) + "，宿主需要 " +
                       std::to_string(VOC_RVC_TRAIN_GPU_API_VERSION);
        binding.error = "RVC CUDA 训练接口版本不兼容（" + facts.detail + "）：模块 " + facts.module_path +
                        " 必须与主程序同版本重建";
        return binding;
    }
    // 2) 必需导出：v2 训练入口与结构化设备探测。
    const auto run_v2 = library.symbol<VocRvcTrainGpuRunV2Fn>("voc_rvc_train_gpu_run_v2");
    const auto devices = library.symbol<VocRvcTrainGpuDevicesFn>("voc_rvc_train_gpu_devices");
    std::vector<const char*> missing;
    if (run_v2 == nullptr) missing.push_back("voc_rvc_train_gpu_run_v2");
    if (devices == nullptr) missing.push_back("voc_rvc_train_gpu_devices");
    if (!missing.empty()) {
        voc::gpu::detail::record_missing_exports(library, missing);
        facts.detail = voc::inference::describe(voc::gpu::last_load_diagnostic());
        binding.error = "RVC CUDA 训练插件 " + facts.module_path +
                        " 缺少必需导出，必须与主程序同版本重建（" + facts.detail + "）";
        return binding;
    }
    facts.exports_ok = true;
    binding.library = std::move(library);
    binding.run_v2 = run_v2;
    binding.devices = devices;
    binding.bound = true;
    return binding;
}

struct BindingCache {
    std::mutex mutex;
    bool bound = false;
    RvcTrainingBinding binding;
    BindingProbeFacts facts;
};

BindingCache& binding_cache() {
    static BindingCache cache;
    return cache;
}

// 取已缓存的成功绑定；失败不缓存，便于下次调用重试并报告最新原因。
bool ensure_binding(RvcTrainingBinding& out, BindingProbeFacts& facts, std::string& error) {
    auto& cache = binding_cache();
    std::lock_guard lock(cache.mutex);
    if (!cache.bound) {
        BindingProbeFacts probed;
        RvcTrainingBinding candidate = bind_rvc_training(probed);
        if (!candidate.bound) {
            facts = probed;
            error = candidate.error;
            return false;
        }
        cache.binding = std::move(candidate);
        cache.facts = probed;
        cache.bound = true;
    }
    out = cache.binding;
    facts = cache.facts;
    return true;
}

} // namespace

namespace voc {
namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

// 领域事件/富结果适配。tasks::Job 是线程、单活动槽、取消与终态的唯一真源；
// 这里只保存 UI 需要的日志、诊断、最新进度和 RvcTrainOutcome（终态结果箱）。
struct RvcTrainEventSink {
    mutable std::mutex mutex;
    std::vector<RvcTrainLogLine> lines;
    RvcTrainDiagnostics diagnostics;
    RvcTrainProgress progress;
    bool has_progress = false;
    std::optional<RvcTrainOutcome> outcome;

    void reset() {
        std::lock_guard lock(mutex);
        lines.clear();
        diagnostics = {};
        progress = {};
        has_progress = false;
        outcome.reset();
    }

    void push_line(std::string text, int level) {
        std::lock_guard lock(mutex);
        lines.push_back(RvcTrainLogLine{std::move(text), level});
        while (lines.size() > 300) lines.erase(lines.begin());
    }

    void push_progress(RvcTrainProgress value, const tasks::JobContext& context) {
        value.fraction = std::clamp(value.fraction, 0.0F, 1.0F);
        const RvcTrainProgress normalized = value;
        {
            std::lock_guard lock(mutex);
            progress = std::move(value);
            has_progress = true;
        }
        context.report(static_cast<double>(normalized.fraction), normalized.stage);
    }

    void push_diagnostic(const RvcTrainLossPoint& point,
                         std::shared_ptr<const rvc::train::TrainMelPreview> preview) {
        std::lock_guard lock(mutex);
        diagnostics.points.push_back(point);
        while (diagnostics.points.size() > kRvcLossHistory) diagnostics.points.pop_front();
        if (preview) diagnostics.mel = std::move(preview);
    }

    void publish_outcome(RvcTrainOutcome value) {
        std::lock_guard lock(mutex);
        outcome = std::move(value);
    }

    bool pending_outcome() const {
        std::lock_guard lock(mutex);
        return outcome.has_value();
    }
};

// 一次 RVC 训练工作项。成功返回 true；取消由 JobContext::stop 驱动并返回 false，
// 由 Job 记录 Cancelled；领域失败在写入富结果后抛出，由 Job 记录 Failed 与错误文本。
// 富结果先于工作项返回写入 EventSink，Job 发布终态之后才触发 completion_signal。
bool run_rvc_train_job(RvcTrainOptions options, const tasks::JobContext& job_context,
                       RvcTrainEventSink& events) {
    const auto started = Clock::now();
    const std::stop_token token = job_context.stop;
    RvcTrainOutcome outcome;
    outcome.stage = options.stage;
    bool published = false;
    auto publish = [&] {
        outcome.seconds = seconds_since(started);
        events.publish_outcome(outcome);
        published = true;
    };
    auto fail = [&](std::string message) -> bool {
        outcome.ok = false;
        outcome.error = std::move(message);
        publish();
        throw std::runtime_error(outcome.error.empty() ? "RVC training failed" : outcome.error);
    };
    try {
        if (options.use_cuda) {
            // R13：先做结构化绑定/版本协商；失败给出缺插件/版本不兼容/缺导出的明确原因。
            RvcTrainingBinding binding;
            BindingProbeFacts facts;
            std::string binding_error;
            if (!ensure_binding(binding, facts, binding_error)) {
                return fail("RVC CUDA 训练不可用：" + rvc_train_devices().reason);
            }
            {
                events.push_line("[GPU] 使用 voc_torch_gpu.dll 训练入口（训练接口 v" +
                                     std::to_string(binding.api_version) + "）", 0);
                struct CallbackContext {
                    RvcTrainEventSink* events = nullptr;
                    const tasks::JobContext* job = nullptr;
                    std::stop_token token;
                    RvcTrainOutcome& outcome;
                } context{&events, &job_context, token, outcome};
                // R13：设备/回退原因由结构化结果回传，不再匹配日志文本（原日志前缀匹配已删除）。
                const auto log_callback = [](void* user, const char* text, int level) {
                    auto& context = *static_cast<CallbackContext*>(user);
                    const std::string_view line = text == nullptr ? "" : text;
                    context.events->push_line(std::string(line), level);
                };
                const auto progress_callback = [](void* user, const char* stage, float fraction, int epoch, int epochs) {
                    auto& context = *static_cast<CallbackContext*>(user);
                    RvcTrainProgress progress;
                    progress.stage = stage == nullptr ? "" : stage;
                    progress.fraction = fraction;
                    progress.epoch = epoch;
                    progress.epochs = epochs;
                    context.events->push_progress(std::move(progress), *context.job);
                };
                const auto loss_callback = [](void* user, long long step, float loss, float mel_loss) {
                    static_cast<CallbackContext*>(user)->events->push_diagnostic(
                        RvcTrainLossPoint{step, loss, mel_loss}, {});
                };
                const auto cancel_callback = [](void* user) -> int {
                    return static_cast<CallbackContext*>(user)->token.stop_requested() ? 1 : 0;
                };
                VocRvcTrainGpuOptions gpu_options{};
                gpu_options.media_path = options.media_path.c_str();
                gpu_options.dataset_dir = options.dataset_dir.c_str();
                gpu_options.assets_root = options.assets_root.c_str();
                gpu_options.base_model = options.base_model.c_str();
                gpu_options.discriminator_base = options.discriminator_base.c_str();
                gpu_options.output_model = options.output_model.c_str();
                gpu_options.epochs = options.epochs;
                gpu_options.batch_size = options.batch_size;
                gpu_options.learning_rate = options.learning_rate;
                gpu_options.max_segments = options.max_segments;
                gpu_options.min_seconds = options.min_seconds;
                gpu_options.max_seconds = options.max_seconds;
                gpu_options.max_minutes = options.max_minutes;
                gpu_options.use_cuda = options.use_cuda ? 1 : 0;
                gpu_options.all_cuda_devices = options.all_cuda_devices ? 1 : 0;
                gpu_options.f0_method = options.f0_method.c_str();
                gpu_options.save_every_epoch = options.save_every_epoch;
                gpu_options.save_latest = options.save_latest ? 1 : 0;
                gpu_options.save_weights = options.save_weights ? 1 : 0;
                gpu_options.amp_init_scale = options.amp_init_scale;
                gpu_options.amp_mode = options.amp_mode;
                gpu_options.n_process = options.n_process;
                gpu_options.feature_devices = options.feature_devices.c_str();
                gpu_options.pitch_devices = options.pitch_devices.c_str();
                gpu_options.dataset_mode = options.dataset_mode;
                gpu_options.single_speaker_id = options.single_speaker_id;
                gpu_options.use_gan = options.use_gan ? 1 : 0;
                gpu_options.build_index = options.build_index ? 1 : 0;
                gpu_options.index_nlist = options.index_nlist;
                gpu_options.hf_teacher = options.hf_teacher ? 1 : 0;
                gpu_options.hf_weight = options.hf_weight;
                gpu_options.official_slicer = options.official_slicer ? 1 : 0;
                gpu_options.index_skip_if_exists = options.index_skip_if_exists ? 1 : 0;
                gpu_options.index_reuse_trained = options.index_reuse_trained ? 1 : 0;
                gpu_options.index_precluster_threshold = options.index_precluster_threshold;
                gpu_options.index_precluster_clusters = options.index_precluster_clusters;
                gpu_options.index_precluster_max_iter = options.index_precluster_max_iter;
                gpu_options.index_precluster_tolerance = options.index_precluster_tolerance;
                gpu_options.index_save_total_features = options.index_save_total_features ? 1 : 0;
                gpu_options.outside_index_root = options.outside_index_root.c_str();
                gpu_options.index_legacy_alias = options.index_legacy_alias ? 1 : 0;
                gpu_options.checkpoint_dir = options.checkpoint_dir.c_str();
                gpu_options.resume = options.resume ? 1 : 0;
                gpu_options.grad_clip = options.grad_clip;
                gpu_options.use_amp = options.use_amp ? 1 : 0;
                gpu_options.cache_data_on_device = options.cache_data_on_device ? 1 : 0;
                gpu_options.cache_data_max_mb = options.cache_data_max_mb;
                gpu_options.stage = static_cast<int>(options.stage);
                char gpu_error[2048]{};
                char gpu_model[2048]{};
                char gpu_index[2048]{};
                char gpu_manifest[2048]{};
                char gpu_checkpoint[2048]{};
                int gpu_segments = 0;
                int gpu_speakers = 1;
                double gpu_seconds = 0.0;
                // R13/R22：版本化结构化结果（先填 struct_size/api_version；插件校验后才写其余字段）。
                VocRvcTrainGpuResult gpu_result{};
                gpu_result.struct_size = static_cast<int>(sizeof(VocRvcTrainGpuResult));
                gpu_result.api_version = VOC_RVC_TRAIN_GPU_API_VERSION;
                gpu_result.device_index = -1;
                const int ok = binding.run_v2(&gpu_options, &context, log_callback, progress_callback, loss_callback,
                    cancel_callback, &gpu_result, gpu_error, static_cast<int>(sizeof(gpu_error)),
                    gpu_model, static_cast<int>(sizeof(gpu_model)), gpu_index, static_cast<int>(sizeof(gpu_index)),
                    gpu_manifest, static_cast<int>(sizeof(gpu_manifest)), gpu_checkpoint,
                    static_cast<int>(sizeof(gpu_checkpoint)), &gpu_segments, &gpu_speakers, &gpu_seconds);
                // 结构化结果 → RvcTrainOutcome（纯映射）：设备/回退原因/更新计数/交付性全部来自插件，
                // 不根据日志文本猜测实际设备。
                RvcTrainGpuOutcome mapped;
                mapped.status = ok != 0 ? 1 : (gpu_result.status == 2 ? 2 : 0);
                mapped.cancel_requested = gpu_result.cancel_requested != 0;
                mapped.used_cuda = gpu_result.used_cuda != 0;
                mapped.device_index = gpu_result.device_index;
                mapped.device = gpu_result.device;
                mapped.fallback_reason = gpu_result.fallback_reason;
                mapped.error = gpu_result.error[0] != '\0' ? std::string(gpu_result.error) : std::string(gpu_error);
                mapped.deliverable = gpu_result.deliverable != 0;
                mapped.no_effective_update = gpu_result.no_effective_update != 0;
                mapped.effective_updates = gpu_result.effective_updates;
                mapped.skipped_updates = gpu_result.skipped_updates;
                mapped.pending_gradients = gpu_result.pending_gradients;
                mapped.model_path = gpu_model;
                mapped.index_path = gpu_index;
                mapped.dataset_manifest = gpu_manifest;
                mapped.checkpoint_dir = gpu_checkpoint;
                mapped.segments = gpu_segments;
                mapped.speaker_count = gpu_speakers;
                mapped.seconds = gpu_seconds;
                mapped.stage = options.stage;
                const RvcTrainOutcome gpu_outcome = map_rvc_train_outcome(mapped);
                outcome.ok = gpu_outcome.ok;
                outcome.cancelled = gpu_outcome.cancelled;
                outcome.cancel_requested = gpu_outcome.cancel_requested;
                outcome.error = gpu_outcome.error;
                outcome.device = gpu_outcome.device;
                outcome.device_index = gpu_outcome.device_index;
                outcome.device_fallback_reason = gpu_outcome.device_fallback_reason;
                outcome.effective_updates = gpu_outcome.effective_updates;
                outcome.skipped_updates = gpu_outcome.skipped_updates;
                outcome.pending_gradients = gpu_outcome.pending_gradients;
                outcome.deliverable = gpu_outcome.deliverable;
                outcome.no_effective_update = gpu_outcome.no_effective_update;
                outcome.terminal = gpu_outcome.terminal;
                if (outcome.ok) {
                    outcome.model_path = gpu_outcome.model_path;
                    outcome.index_path = gpu_outcome.index_path;
                    outcome.dataset_manifest = gpu_outcome.dataset_manifest;
                    outcome.checkpoint_dir = gpu_outcome.checkpoint_dir;
                    outcome.segments = gpu_outcome.segments;
                    outcome.speaker_count = gpu_outcome.speaker_count;
                    outcome.seconds = gpu_seconds;
                    // R11：GPU 路径同样记录稳定清单身份——在可信提交（插件返回成功）时由宿主重新读取
                    // 真实 last_write_time；清单不可读时不伪造时间（后续建索引不会复用本次模型）。
                    if (!outcome.dataset_manifest.empty()) {
                        const RvcManifestIdentity identity = rvc_capture_manifest_identity(outcome.dataset_manifest);
                        if (identity.valid()) {
                            outcome.dataset_modified = identity.modified;
                        } else {
                            events.push_line("[audit] GPU 训练回传的数据集清单不可读，未能记录清单修改时间（后续建索引将不复用本次模型）：" +
                                                 outcome.dataset_manifest,
                                             3);
                        }
                    }
                    if (!outcome.device_fallback_reason.empty()) {
                        events.push_line("[audit] " + outcome.device_fallback_reason, 0);
                    }
                    publish();
                    return true;
                }
                if (outcome.cancelled || (token.stop_requested() && !outcome.no_effective_update)) {
                    outcome.cancelled = true;
                    outcome.ok = false;
                    outcome.deliverable = false;
                    if (outcome.error.empty()) outcome.error = "已取消";
                    outcome.cancel_requested = true;
                    outcome.terminal = classify_rvc_train_terminal(false, true, false, true);
                    publish();
                    return false;
                }
                return fail(outcome.error.empty() ? std::string("RVC CUDA 训练失败") : outcome.error);
            }
        }

        outcome = run_rvc_training(options, token, {
            .log = [&events](const std::string& line, int level) { events.push_line(line, level); },
            .progress = [&events, &job_context](const RvcTrainProgress& progress) {
                events.push_progress(progress, job_context);
            },
            .diagnostic = [&events](const RvcTrainLossPoint& point, auto preview) {
                events.push_diagnostic(point, std::move(preview));
            },
        });
        outcome.device = "cpu";
        outcome.device_index = -1;
        // R11：内建（CPU）路径在成功提交时同样核对并记录清单真实修改时间（与 GPU 路径口径一致）。
        if (outcome.ok && !outcome.dataset_manifest.empty()) {
            const RvcManifestIdentity identity = rvc_capture_manifest_identity(outcome.dataset_manifest);
            if (identity.valid()) outcome.dataset_modified = identity.modified;
        }
        const bool ok = outcome.ok;
        publish();
        if (ok) return true;
        if (outcome.cancelled || token.stop_requested()) return false;
        throw std::runtime_error(outcome.error.empty() ? "RVC training failed" : outcome.error);
    } catch (...) {
        if (!published) {
            outcome.ok = false;
            outcome.cancelled = token.stop_requested();
            outcome.error = outcome.cancelled ? "已取消" : "训练异常：未知错误";
            try { publish(); } catch (...) {}
        }
        throw;
    }
}

} // namespace

// R13：结构化 RVC 训练设备查询。状态区分已禁用/缺插件/版本握手失败/缺导出/无可用 CUDA 设备/可用，
// 并给出实际可用卡数；不匹配日志文本，也不以“训练入口地址存在”代表 GPU 可用。
RvcTrainDevices rvc_train_devices() {
    RvcTrainingBinding binding;
    BindingProbeFacts facts;
    std::string binding_error;
    if (!ensure_binding(binding, facts, binding_error)) {
        RvcTrainDeviceProbe probe;
        probe.disabled = facts.disabled;
        probe.plugin_present = facts.plugin_present;
        probe.api_version_ok = facts.api_version_ok;
        probe.exports_ok = facts.exports_ok;
        probe.cuda_available = false;
        return describe_rvc_train_devices(probe, facts.detail);
    }
    // 绑定成功后再询问插件实际可用设备；探测结构同样做版本/大小校验。
    VocRvcTrainGpuDevices abi{};
    abi.struct_size = static_cast<int>(sizeof(VocRvcTrainGpuDevices));
    abi.api_version = VOC_RVC_TRAIN_GPU_API_VERSION;
    (void)binding.devices(&abi);
    RvcTrainDeviceProbe probe;
    probe.plugin_present = true;
    probe.api_version_ok = true;
    probe.exports_ok = true;
    if (abi.cpu_available == 0 && abi.reason[0] == '\0') {
        // 插件未按本版本结构填写任何字段：设备探测接口不兼容（视为版本不匹配，不臆测设备）。
        probe.api_version_ok = false;
        return describe_rvc_train_devices(probe, "设备探测结构被插件拒绝（接口版本不兼容，需与主程序同版本重建）");
    }
    probe.cuda_available = abi.cuda_available != 0 && abi.cuda_device_count > 0;
    probe.cuda_device_count = abi.cuda_device_count;
    return describe_rvc_train_devices(probe, abi.cuda_available != 0 ? std::string{} : std::string(abi.reason));
}

bool rvc_train_cuda_available() {
    // R13：实际 CUDA 可用性来自插件结构化探测（可用 CUDA 设备），不再只查函数地址。
    return rvc_train_devices().state == RvcTrainDeviceState::Available;
}

std::string rvc_train_device_info() {
    const RvcTrainDevices devices = rvc_train_devices();
    if (devices.state == RvcTrainDeviceState::Available) {
        return "CPU / CUDA · voc_torch_gpu.dll（训练接口 v" +
               std::to_string(VOC_RVC_TRAIN_GPU_API_VERSION) + "，可用 CUDA 设备 " +
               std::to_string(devices.cuda_device_count) + " 张）";
    }
    return "当前可用设备为 CPU · " + devices.reason;
}

struct RvcTrainRunner::Impl {
    // 单活动槽/取消/终态由 Job 管理；events 只做领域事件与富结果适配。
    std::shared_ptr<RvcTrainEventSink> events = std::make_shared<RvcTrainEventSink>();
    tasks::Job<std::monostate> job;
    // 仅串行化 start() 的“检查-清空事件-提交”，不是生命周期状态镜像。
    mutable std::mutex start_mutex;

    bool busy() const {
        return job.running() || events->pending_outcome();
    }
};

RvcTrainRunner::RvcTrainRunner() : impl_(std::make_unique<Impl>()) {}

RvcTrainRunner::~RvcTrainRunner() = default;

bool RvcTrainRunner::start(RvcTrainOptions options) {
    std::lock_guard start_lock(impl_->start_mutex);
    if (impl_->job.running()) return false;
    // The request is self-contained: callers build resume/grad_clip from their
    // explicit configuration; the runner never rewrites them from process-wide state.
    const auto events = impl_->events;
    events->reset();
    return impl_->job.start([events, opts = std::move(options)](tasks::JobContext context) mutable {
        (void)run_rvc_train_job(std::move(opts), context, *events);
        return std::monostate{};
    });
}

void RvcTrainRunner::cancel() {
    impl_->job.cancel();
}

void RvcTrainRunner::set_completion_signal(std::move_only_function<void() noexcept> signal) {
    impl_->job.set_completion_signal(std::move(signal));
}

bool RvcTrainRunner::running() const {
    return impl_->job.running();
}

bool RvcTrainRunner::busy() const {
    return impl_->busy();
}

const char* rvc_train_stage_name(RvcTrainStage stage) {
    switch (stage) {
    case RvcTrainStage::Preprocess: return "预处理";
    case RvcTrainStage::Features: return "提取特征";
    case RvcTrainStage::Model: return "训练模型";
    case RvcTrainStage::Index: return "构建索引";
    default: return "一键训练";
    }
}

std::vector<RvcTrainLogLine> RvcTrainRunner::drain_lines() {
    std::vector<RvcTrainLogLine> out;
    {
        std::lock_guard lock(impl_->events->mutex);
        out.swap(impl_->events->lines);
    }
    return out;
}

RvcTrainDiagnostics RvcTrainRunner::drain_diagnostics() {
    RvcTrainDiagnostics result;
    {
        std::lock_guard lock(impl_->events->mutex);
        result.points.swap(impl_->events->diagnostics.points);
        result.mel = std::move(impl_->events->diagnostics.mel);
    }
    return result;
}

bool RvcTrainRunner::take_progress(RvcTrainProgress& out) {
    std::lock_guard lock(impl_->events->mutex);
    if (!impl_->events->has_progress) return false;
    out = impl_->events->progress;
    impl_->events->has_progress = false;
    return true;
}

bool RvcTrainRunner::take_outcome(RvcTrainOutcome& out) {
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

}  // namespace voc
