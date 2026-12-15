module voc.training.conversion.rvc.backend;
import std;
import voc.foundation.paths;

extern "C++" {
namespace voc {
namespace {

std::mutex& registry_mutex() {
    static std::mutex mutex;
    return mutex;
}

std::shared_ptr<RvcTrainingBackend>& registry_slot() {
    static std::shared_ptr<RvcTrainingBackend> slot;
    return slot;
}

} // namespace

void install_rvc_training_backend(std::shared_ptr<RvcTrainingBackend> backend) {
    std::lock_guard lock(registry_mutex());
    registry_slot() = std::move(backend);
}

void uninstall_rvc_training_backend() noexcept {
    try {
        std::lock_guard lock(registry_mutex());
        registry_slot().reset();
    } catch (...) {
    }
}

std::shared_ptr<RvcTrainingBackend> rvc_training_backend() {
    std::lock_guard lock(registry_mutex());
    return registry_slot();
}

std::shared_ptr<RvcTrainingBackend> require_rvc_training_backend() {
    if (auto backend = rvc_training_backend()) return backend;
    throw std::runtime_error(
        "RVC Torch 训练后端尚未安装：组合根需链接 voc_rvc_training_backend 并安装 RvcTrainingSession"
        "（voc::install_torch_rvc_training_session）");
}

std::string rvc_prepared_manifest(const std::string& dataset_dir) {
    const auto staged = path_join(dataset_dir, "dataset/manifest.json");
    const auto one_click = path_join(dataset_dir, "manifest.json");
    std::error_code staged_error;
    std::error_code one_click_error;
    auto staged_time = std::filesystem::last_write_time(to_path(staged), staged_error);
    std::error_code preprocess_error;
    const auto latest_preprocess = std::filesystem::last_write_time(
        to_path(path_join(dataset_dir, "preprocessed/manifest.json")), preprocess_error);
    if (!preprocess_error) {
        staged_time = std::max(staged_time, latest_preprocess);
        staged_error.clear();
    }
    const auto one_click_time = std::filesystem::last_write_time(to_path(one_click), one_click_error);
    return !staged_error && (one_click_error || staged_time >= one_click_time) ? staged : one_click;
}

std::string rvc_speaker_source_path(const std::string& dataset_dir) {
    return path_join(dataset_dir, "multispeaker_source.json");
}

RvcTrainTerminal classify_rvc_train_terminal(bool ok, bool cancelled, bool no_effective_update,
                                            bool cancel_requested) noexcept {
    if (ok) return cancel_requested ? RvcTrainTerminal::CompletedAfterCancelRequest : RvcTrainTerminal::Completed;
    if (cancelled) return RvcTrainTerminal::Stopped;
    if (no_effective_update) return RvcTrainTerminal::NoEffectiveUpdate;
    return RvcTrainTerminal::Failed;
}

std::string_view rvc_train_terminal_name(RvcTrainTerminal terminal) noexcept {
    switch (terminal) {
    case RvcTrainTerminal::Failed: return "failed";
    case RvcTrainTerminal::Completed: return "completed";
    case RvcTrainTerminal::CompletedAfterCancelRequest: return "completed-after-cancel-request";
    case RvcTrainTerminal::Stopped: return "stopped";
    case RvcTrainTerminal::NoEffectiveUpdate: return "no-effective-update";
    }
    return "unknown";
}

RvcManifestIdentity rvc_capture_manifest_identity(const std::string& manifest_path) {
    RvcManifestIdentity identity;
    if (manifest_path.empty()) return identity;
    std::error_code error;
    const auto modified = std::filesystem::last_write_time(to_path(manifest_path), error);
    // 默认构造的 file_time_type 表示“没有身份”：与真实文件时间区分开，避免把空时间当有效身份。
    if (error || modified == std::filesystem::file_time_type{}) return identity;
    identity.path = manifest_path;
    identity.modified = modified;
    return identity;
}

bool rvc_manifest_identity_matches(const RvcManifestIdentity& recorded, const std::string& candidate_manifest) {
    if (!recorded.valid() || candidate_manifest.empty() || recorded.path != candidate_manifest) return false;
    const RvcManifestIdentity current = rvc_capture_manifest_identity(candidate_manifest);
    return current.valid() && current.modified == recorded.modified;
}

RvcTrainDeviceState classify_rvc_train_device(const RvcTrainDeviceProbe& probe) noexcept {
    if (probe.disabled) return RvcTrainDeviceState::Disabled;
    if (!probe.plugin_present) return RvcTrainDeviceState::PluginMissing;
    if (!probe.api_version_ok) return RvcTrainDeviceState::ApiMismatch;
    if (!probe.exports_ok) return RvcTrainDeviceState::MissingExports;
    if (!probe.cuda_available || probe.cuda_device_count <= 0) return RvcTrainDeviceState::NoCudaDevice;
    return RvcTrainDeviceState::Available;
}

std::string_view rvc_train_device_state_name(RvcTrainDeviceState state) noexcept {
    switch (state) {
    case RvcTrainDeviceState::Available: return "available";
    case RvcTrainDeviceState::Disabled: return "disabled";
    case RvcTrainDeviceState::PluginMissing: return "plugin-missing";
    case RvcTrainDeviceState::ApiMismatch: return "api-mismatch";
    case RvcTrainDeviceState::MissingExports: return "missing-exports";
    case RvcTrainDeviceState::NoCudaDevice: return "no-cuda-device";
    }
    return "unknown";
}

RvcTrainDevices describe_rvc_train_devices(const RvcTrainDeviceProbe& probe, const std::string& detail) {
    RvcTrainDevices devices;
    devices.state = classify_rvc_train_device(probe);
    const std::string suffix = detail.empty() ? std::string{} : std::string{"（"} + detail + "）";
    switch (devices.state) {
    case RvcTrainDeviceState::Available:
        devices.cuda_available = true;
        devices.cuda_device_count = probe.cuda_device_count;
        devices.reason = "RVC CUDA 训练可用（voc_torch_gpu.dll，可用 CUDA 设备 " +
                         std::to_string(probe.cuda_device_count) + " 张）" + suffix;
        break;
    case RvcTrainDeviceState::Disabled:
        devices.reason = "RVC CUDA 训练已禁用（VOC_DISABLE_GPU_MODULE）" + suffix;
        break;
    case RvcTrainDeviceState::PluginMissing:
        devices.reason = "未找到或无法加载 RVC CUDA 训练插件（voc_torch_gpu.dll）" + suffix;
        break;
    case RvcTrainDeviceState::ApiMismatch:
        devices.reason = "RVC CUDA 训练插件接口版本不兼容或握手失败，必须与主程序同版本重建" + suffix;
        break;
    case RvcTrainDeviceState::MissingExports:
        devices.reason = "RVC CUDA 训练插件缺少必需导出（voc_rvc_train_gpu_run_v2 / voc_rvc_train_gpu_devices），"
                         "必须与主程序同版本重建" + suffix;
        break;
    case RvcTrainDeviceState::NoCudaDevice:
        devices.reason = "RVC CUDA 训练入口已加载，但当前没有可用的 CUDA 训练设备" +
                         (detail.empty() ? std::string{} : "：" + detail);
        break;
    }
    return devices;
}

RvcTrainOutcome map_rvc_train_outcome(const RvcTrainGpuOutcome& gpu) {
    RvcTrainOutcome outcome;
    outcome.stage = gpu.stage;
    outcome.ok = gpu.status == 1;
    outcome.cancelled = gpu.status == 2;
    outcome.cancel_requested = gpu.cancel_requested;
    outcome.error = gpu.error;
    if (!outcome.ok && outcome.error.empty()) outcome.error = outcome.cancelled ? "已取消" : "RVC CUDA 训练失败";
    outcome.device = gpu.device;
    outcome.device_index = gpu.used_cuda ? gpu.device_index : -1;
    outcome.device_fallback_reason = gpu.fallback_reason;
    outcome.effective_updates = gpu.effective_updates;
    outcome.skipped_updates = gpu.skipped_updates;
    outcome.pending_gradients = gpu.pending_gradients;
    outcome.no_effective_update = gpu.no_effective_update;
    outcome.deliverable = outcome.ok && gpu.deliverable;
    outcome.terminal = classify_rvc_train_terminal(outcome.ok, outcome.cancelled, outcome.no_effective_update,
                                                   outcome.cancel_requested);
    // 诊断断点位置在失败/零更新时也保留（用于提示“已写出的检查点仅作诊断断点”）。
    outcome.checkpoint_dir = gpu.checkpoint_dir;
    if (outcome.ok) {
        outcome.model_path = gpu.model_path;
        outcome.index_path = gpu.index_path;
        outcome.dataset_manifest = gpu.dataset_manifest;
        outcome.segments = gpu.segments;
        outcome.speaker_count = gpu.speaker_count;
        outcome.seconds = gpu.seconds;
    }
    return outcome;
}

} // namespace voc
} // extern "C++"
