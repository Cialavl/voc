module voc.training.gsv.gpu_client;
import std;
import gsv.training.job;
import voc.training.synthesis.gsv.gpu_abi;
import voc.inference.service.runtime;
import voc.foundation.paths;

namespace voc::training {
namespace {

using VersionFn = int (*)();
using AvailableFn = int (*)();
using RunFn = int (*)(const GsvTrainRequest*, GsvTrainLogFn, GsvTrainProgressFn, GsvTrainCancelledFn, void*, char*,
                      int);
using RunV2Fn = int (*)(const GsvTrainRequest*, GsvTrainLogFn, GsvTrainProgressV2Fn, GsvTrainCancelledFn, void*,
                        GsvTrainRunOutcome*, char*, int);

struct Binding {
    gpu::RuntimeLibrary library;
    VersionFn version = nullptr;
    AvailableFn available = nullptr;
    RunFn run = nullptr;
    RunV2Fn run_v2 = nullptr;
    int api_version = 0;
};

// 分层探测结果：模块可打开 / 版本协商 / 导出齐全 / 设备可用各自独立。
struct Probe {
    bool plugin_present = false;
    bool api_version_ok = false;
    bool exports_ok = false;
    bool cuda_available = false;
    int api_version = 0;
    bool supports_published_paths = false;
    std::string module_path;
    std::string detail;
};

struct Cache {
    std::mutex mutex;
    bool loaded = false;
    Binding binding;
    Probe probe;
};

Cache& cache() {
    static Cache value;
    return value;
}

// Reason for the most recent binding() failure on this thread. Opening failures stay
// in gpu::last_load_diagnostic(); this carries version/missing-export details that
// only this client checks after a successful open.
thread_local std::string g_binding_error;

std::string utf8_generic(const std::filesystem::path& path) {
    const auto text = path.generic_u8string();
    return std::string(reinterpret_cast<const char*>(text.data()), text.size());
}

void refresh_availability(Probe& probe, const Binding& binding) {
    probe.cuda_available = binding.available != nullptr && binding.available() != 0;
}

// 打开模块并做一次版本/导出协商；失败时不缓存，下一次调用可重新报告原因。
bool bind_once(const std::string& hint_dir, Binding& binding, Probe& probe) {
    probe = {};
    auto library = gpu::RuntimeLibrary::open_engine(VOC_INFERENCE_GSV, to_path(hint_dir));
    if (!library) {
        probe.detail = "无法加载 GPT-SoVITS CUDA 训练后端：" + voc::inference::describe(gpu::last_load_diagnostic());
        return false;
    }
    probe.plugin_present = true;
    probe.module_path = utf8_generic(library.path());
    const auto version_fn = library.symbol<VersionFn>("gsv_train_api_version");
    const auto available_fn = library.symbol<AvailableFn>("gsv_train_available");
    const auto run_fn = library.symbol<RunFn>("gsv_train_run");
    const auto run_v2_fn = library.symbol<RunV2Fn>("gsv_train_run_v2");
    std::vector<const char*> missing;
    if (!version_fn) missing.push_back("gsv_train_api_version");
    if (!available_fn) missing.push_back("gsv_train_available");
    if (!run_fn) missing.push_back("gsv_train_run");
    if (!missing.empty()) {
        gpu::detail::record_missing_exports(library, missing);
        probe.detail = "无法加载 GPT-SoVITS CUDA 训练后端：" + voc::inference::describe(gpu::last_load_diagnostic());
        return false;
    }
    const int api_version = version_fn();
    probe.api_version = api_version;
    probe.api_version_ok = api_version >= 1 && api_version <= GSV_TRAIN_API_VERSION;
    if (!probe.api_version_ok) {
        probe.detail = std::format(
            "GPT-SoVITS GPU 训练接口版本不兼容：模块 {} 报告版本 {}，宿主支持 1..{}，必须与主程序同版本重建",
            probe.module_path, api_version, GSV_TRAIN_API_VERSION);
        return false;
    }
    if (api_version >= 2 && !run_v2_fn) missing.push_back("gsv_train_run_v2");
    if (!missing.empty()) {
        std::string names;
        for (const char* name : missing) {
            if (!names.empty()) names += ", ";
            names += name;
        }
        gpu::detail::record_missing_exports(library, missing);
        probe.detail = std::format("GPT-SoVITS GPU 训练模块 {} 缺少导出 {}，请与主程序同版本重建",
                                   probe.module_path, names);
        return false;
    }
    probe.exports_ok = true;
    binding.library = std::move(library);
    binding.version = version_fn;
    binding.available = available_fn;
    binding.run = run_fn;
    binding.run_v2 = run_v2_fn;
    binding.api_version = api_version;
    probe.supports_published_paths = api_version >= 2 && run_v2_fn != nullptr;
    return true;
}

Binding current_binding(const std::string& hint_dir, Probe& probe) {
    auto& state = cache();
    std::lock_guard lock(state.mutex);
    g_binding_error.clear();
    if (state.loaded) {
        probe = state.probe;
        refresh_availability(probe, state.binding);
        return state.binding;
    }
    Binding candidate;
    Probe candidate_probe;
    if (!bind_once(hint_dir, candidate, candidate_probe)) {
        g_binding_error = candidate_probe.detail;
        probe = candidate_probe;
        return {};
    }
    state.binding = candidate;
    state.probe = candidate_probe;
    state.loaded = true;
    probe = state.probe;
    refresh_availability(probe, state.binding);
    return candidate;
}

struct RunContext {
    GsvTrainLogFn log = nullptr;
    GsvTrainCancelledFn cancelled = nullptr;
    void* user = nullptr;
    const GsvTrainingProgressFn* progress = nullptr;
    GsvTrainingOutcome* outcome = nullptr;
};

void forward_log(void* user, int level, const char* message) {
    const auto* context = static_cast<RunContext*>(user);
    if (context->log != nullptr) context->log(context->user, level, message);
}

int forward_cancelled(void* user) {
    const auto* context = static_cast<RunContext*>(user);
    return context->cancelled != nullptr && context->cancelled(context->user) != 0 ? 1 : 0;
}

void forward_progress_v1(void* user, int stage, int epoch, int epochs, std::int64_t global_step, int batch, int batches,
                         double loss) {
    const auto* context = static_cast<RunContext*>(user);
    if (context->progress == nullptr || !*context->progress) return;
    (*context->progress)(GsvTrainingProgress{.stage = stage,
                                             .epoch = epoch,
                                             .epochs = epochs,
                                             .batch = batch,
                                             .batches = batches,
                                             .global_step = global_step,
                                             .loss = loss});
}

void forward_progress_v2(void* user, const GsvTrainProgressV2* update) {
    const auto* context = static_cast<RunContext*>(user);
    if (context->progress == nullptr || !*context->progress || update == nullptr) return;
    GsvTrainingProgress event{.stage = update->stage,
                              .epoch = update->epoch,
                              .epochs = update->epochs,
                              .batch = update->batch,
                              .batches = update->batches,
                              .global_step = update->global_step,
                              .loss = update->loss,
                              .checkpoint = update->checkpoint ? update->checkpoint : "",
                              .weights = update->weights ? update->weights : "",
                              .effective_updates = update->effective_updates,
                              .skipped_updates = update->skipped_updates,
                              .pending_gradients = update->pending_gradients};
    if (context->outcome != nullptr) {
        if (!event.checkpoint.empty()) context->outcome->checkpoint = event.checkpoint;
        if (!event.weights.empty()) context->outcome->weights = event.weights;
    }
    (*context->progress)(event);
}

} // namespace

GsvTrainingDeviceStatus query_gpu_training_devices(const std::string& hint_dir) {
    Probe probe;
    const auto binding = current_binding(hint_dir, probe);
    (void)binding;
    GsvTrainingDeviceStatus status;
    status.plugin_present = probe.plugin_present;
    status.api_version_ok = probe.api_version_ok;
    status.exports_ok = probe.exports_ok;
    status.cuda_available = probe.cuda_available;
    status.api_version = probe.api_version;
    status.supports_published_paths = probe.supports_published_paths;
    status.module_path = probe.module_path;
    status.state = gsv::train::classify_training_gpu_device(
        {.plugin_present = probe.plugin_present,
         .api_version_ok = probe.api_version_ok,
         .exports_ok = probe.exports_ok,
         .cuda_available = probe.cuda_available});
    switch (status.state) {
    case gsv::train::TrainingGpuDeviceState::Available:
        status.detail = status.supports_published_paths
                            ? "GPT-SoVITS CUDA 训练可用（接口 v2：回传发布产物路径）"
                            : "GPT-SoVITS CUDA 训练可用（旧接口：发布路径需宿主按命名规则兜底）";
        break;
    case gsv::train::TrainingGpuDeviceState::PluginMissing:
        status.detail = probe.detail.empty() ? "未找到 GPT-SoVITS CUDA 训练模块（voc_torch_gpu.dll）" : probe.detail;
        break;
    case gsv::train::TrainingGpuDeviceState::ApiMismatch:
        status.detail = probe.detail;
        break;
    case gsv::train::TrainingGpuDeviceState::MissingExports:
        status.detail = probe.detail;
        break;
    case gsv::train::TrainingGpuDeviceState::NoCudaDevice:
        status.detail = "GPT-SoVITS CUDA 训练入口已加载，但没有可用的 CUDA 训练设备";
        break;
    }
    return status;
}

bool gpu_training_available(const std::string& hint_dir) {
    return query_gpu_training_devices(hint_dir).state == gsv::train::TrainingGpuDeviceState::Available;
}

GsvTrainingOutcome run_gpu_training(const GsvTrainRequest& request, GsvTrainLogFn log,
                                    const GsvTrainingProgressFn& progress, GsvTrainCancelledFn cancelled,
                                    void* user) {
    GsvTrainingOutcome outcome;
    Probe probe;
    const auto binding = current_binding({}, probe);
    if (binding.run == nullptr || binding.available == nullptr) {
        outcome.rc = -100;
        outcome.error = !g_binding_error.empty() ? g_binding_error
                          : probe.detail.empty() ? "GPT-SoVITS CUDA 训练入口或设备不可用"
                                                 : probe.detail;
        return outcome;
    }
    RunContext context{.log = log,
                       .cancelled = cancelled,
                       .user = user,
                       .progress = &progress,
                       .outcome = &outcome};
    char error[1024]{};
    if (binding.run_v2 != nullptr && binding.api_version >= 2) {
        GsvTrainRunOutcome abi{};
        abi.struct_size = static_cast<std::int32_t>(sizeof(GsvTrainRunOutcome));
        abi.api_version = GSV_TRAIN_API_VERSION;
        abi.device_index = -1;
        outcome.rc = binding.run_v2(&request, forward_log, forward_progress_v2, forward_cancelled, &context, &abi,
                                    error, static_cast<int>(sizeof(error)));
        outcome.published_paths_supported = true;
        outcome.cancel_requested = abi.cancel_requested != 0;
        outcome.stopped = abi.stopped != 0;
        outcome.completed = abi.completed != 0;
        outcome.published = abi.published != 0 || !outcome.checkpoint.empty() || !outcome.weights.empty();
        outcome.device_index = abi.device_index;
        outcome.device = abi.device;
        if (outcome.rc < 0) outcome.error = error[0] ? error : "GPU 训练失败";
        return outcome;
    }
    // 旧 v1 插件：没有设备策略/发布路径，行为保持原样，由宿主按旧规则兜底。
    outcome.rc = binding.run(&request, forward_log, forward_progress_v1, forward_cancelled, &context, error,
                             static_cast<int>(sizeof(error)));
    outcome.published_paths_supported = false;
    outcome.cancel_requested = outcome.rc == 1;
    outcome.stopped = outcome.rc == 1;
    outcome.completed = outcome.rc == 0;
    const auto label = gsv::train::training_device_label(request.devices ? request.devices : "");
    outcome.device_index = label.device_index;
    outcome.device = label.label;
    if (outcome.rc < 0) outcome.error = error[0] ? error : "GPU 训练失败";
    return outcome;
}

} // namespace voc::training
