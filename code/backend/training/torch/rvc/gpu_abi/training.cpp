module;

#include <cstring>

module voc.training.conversion.rvc.gpu_abi.rvc_train_gpu_api;
import std;
import voc.compute.runtime;
import voc.training.conversion.rvc;

extern "C++" {
namespace {

std::string text_of(const char* value) {
    return value == nullptr ? std::string() : std::string(value);
}

void copy_text(char* dst, int size, const std::string& text) {
    if (dst == nullptr || size <= 0) return;
    const std::size_t n = std::min<std::size_t>(static_cast<std::size_t>(size - 1), text.size());
    if (n > 0) std::memcpy(dst, text.data(), n);
    dst[n] = '\0';
}

template <std::size_t N>
void copy_array(char (&dst)[N], const std::string& text) {
    const std::size_t n = std::min(text.size(), N - 1);
    if (n > 0) std::memcpy(dst, text.data(), n);
    dst[n] = '\0';
}

voc::RvcTrainStage stage_of(int value) {
    switch (value) {
    case 1: return voc::RvcTrainStage::Preprocess;
    case 2: return voc::RvcTrainStage::Features;
    case 3: return voc::RvcTrainStage::Model;
    case 4: return voc::RvcTrainStage::Index;
    default: return voc::RvcTrainStage::All;
    }
}

// 宿主 C 选项 → 内部请求（字段一一对应，既有映射语义不变）。
voc::RvcTrainOptions map_options(const VocRvcTrainGpuOptions& options) {
    voc::RvcTrainOptions request;
    request.media_path = text_of(options.media_path);
    request.dataset_dir = text_of(options.dataset_dir);
    request.assets_root = text_of(options.assets_root);
    request.base_model = text_of(options.base_model);
    request.discriminator_base = text_of(options.discriminator_base);
    request.output_model = text_of(options.output_model);
    request.epochs = options.epochs;
    request.batch_size = options.batch_size;
    request.learning_rate = options.learning_rate;
    request.max_segments = options.max_segments;
    request.min_seconds = options.min_seconds;
    request.max_seconds = options.max_seconds;
    request.max_minutes = options.max_minutes;
    request.use_cuda = options.use_cuda != 0;
    request.all_cuda_devices = options.all_cuda_devices != 0;
    request.f0_method = text_of(options.f0_method);
    request.save_every_epoch = options.save_every_epoch;
    request.save_latest = options.save_latest != 0;
    request.save_weights = options.save_weights != 0;
    request.amp_init_scale = options.amp_init_scale;
    request.amp_mode = options.amp_mode;
    request.n_process = options.n_process;
    request.feature_devices = text_of(options.feature_devices);
    request.pitch_devices = text_of(options.pitch_devices);
    request.dataset_mode = options.dataset_mode;
    request.single_speaker_id = options.single_speaker_id;
    request.use_gan = options.use_gan != 0;
    request.build_index = options.build_index != 0;
    request.index_nlist = options.index_nlist;
    request.hf_teacher = options.hf_teacher != 0;
    request.hf_weight = options.hf_weight;
    request.official_slicer = options.official_slicer != 0;
    request.index_skip_if_exists = options.index_skip_if_exists != 0;
    request.index_reuse_trained = options.index_reuse_trained != 0;
    request.index_precluster_threshold = options.index_precluster_threshold;
    request.index_precluster_clusters = options.index_precluster_clusters;
    request.index_precluster_max_iter = options.index_precluster_max_iter;
    request.index_precluster_tolerance = options.index_precluster_tolerance;
    request.index_save_total_features = options.index_save_total_features != 0;
    request.outside_index_root = text_of(options.outside_index_root);
    request.index_legacy_alias = options.index_legacy_alias != 0;
    request.checkpoint_dir = text_of(options.checkpoint_dir);
    request.resume = options.resume != 0;
    request.grad_clip = options.grad_clip;
    request.use_amp = options.use_amp != 0;
    request.cache_data_on_device = options.cache_data_on_device != 0;
    request.cache_data_max_mb = options.cache_data_max_mb;
    request.stage = stage_of(options.stage);
    return request;
}

// v1/v2 共用执行体。result == nullptr 表示旧 v1 调用（不写结构化结果）。
int run_training_impl(const VocRvcTrainGpuOptions* options, void* user,
                      VocRvcTrainGpuLogFn log_fn, VocRvcTrainGpuProgressFn progress_fn,
                      VocRvcTrainGpuLossFn loss_fn, VocRvcTrainGpuCancelFn cancel_fn,
                      VocRvcTrainGpuResult* result, char* error, int error_size, char* model_path,
                      int model_size, char* index_path, int index_size, char* manifest, int manifest_size,
                      char* checkpoint_dir, int checkpoint_size, int* segments, int* speaker_count,
                      double* seconds, long long* modified = nullptr) {
    if (options == nullptr) {
        copy_text(error, error_size, "RVC 训练 GPU 模块收到空参数");
        return 0;
    }
    if (result != nullptr &&
        (result->struct_size != static_cast<int>(sizeof(VocRvcTrainGpuResult)) ||
         result->api_version != VOC_RVC_TRAIN_GPU_API_VERSION)) {
        // 版本/大小不匹配：在触碰其他字段、转换请求或打开设备之前拒绝。
        copy_text(error, error_size,
                  "RVC 训练 GPU 接口版本不兼容（结果结构大小或 API 版本不匹配），必须与主程序同版本重建");
        return 0;
    }
    const voc::RvcTrainOptions request = map_options(*options);
    std::stop_source stop;
    // R22：独立取消监视线程轮询宿主取消回调（约 25ms），命中即请求内部停止源；不依赖日志/进度
    // 回调频率，因此长时间不回调的计算阶段也能在可中断点停止。
    const auto host_cancelled = [&] { return cancel_fn != nullptr && cancel_fn(user) != 0; };
    voc::RvcTrainCancelWatcher watcher(stop, [&] { return host_cancelled(); });
    // 进入耗时阶段前同步检查一次，不等下一次轮询。
    if (host_cancelled() || watcher.poll_now()) stop.request_stop();
    const auto check_cancel = [&] {
        if (host_cancelled() || watcher.requested()) stop.request_stop();
    };
    const auto outcome = voc::run_rvc_training(request, stop.get_token(), {
        .log = [&](const std::string& line, int level) {
            check_cancel();
            if (log_fn) log_fn(user, line.c_str(), level);
        },
        .progress = [&](const voc::RvcTrainProgress& progress) {
            check_cancel();
            if (progress_fn) progress_fn(user, progress.stage.c_str(), progress.fraction, progress.epoch, progress.epochs);
        },
        .diagnostic = [&](const voc::RvcTrainLossPoint& point, const auto&) {
            if (loss_fn) loss_fn(user, point.step, point.loss, point.mel_loss);
        },
    });
    // 训练返回后先读取宿主取消状态，再停止并汇合监视线程，最后才提交/回传结果（R22）。
    const bool cancel_requested = watcher.requested() || host_cancelled();
    watcher.stop_now();
    if (modified) *modified = outcome.dataset_modified.time_since_epoch().count();
    if (seconds) *seconds = outcome.seconds;
    if (segments) *segments = outcome.segments;
    if (speaker_count) *speaker_count = outcome.speaker_count;
    copy_text(model_path, model_size, outcome.model_path);
    copy_text(index_path, index_size, outcome.index_path);
    copy_text(manifest, manifest_size, outcome.dataset_manifest);
    copy_text(checkpoint_dir, checkpoint_size, outcome.checkpoint_dir);
    const std::string error_text =
        outcome.ok ? std::string{}
                   : (outcome.error.empty() ? (outcome.cancelled ? std::string("已取消") : std::string("RVC 训练失败"))
                                            : outcome.error);
    if (!outcome.ok) copy_text(error, error_size, error_text);
    if (result != nullptr) {
        result->status = outcome.ok ? 1 : (outcome.cancelled ? 2 : 0);
        result->cancel_requested = cancel_requested ? 1 : 0;
        result->used_cuda = outcome.device.starts_with("cuda") ? 1 : 0;
        result->device_index = outcome.device_index;
        result->effective_updates = static_cast<int>(outcome.effective_updates);
        result->skipped_updates = static_cast<int>(outcome.skipped_updates);
        result->pending_gradients = static_cast<int>(outcome.pending_gradients);
        result->deliverable = outcome.deliverable ? 1 : 0;
        result->no_effective_update = outcome.no_effective_update ? 1 : 0;
        result->segments = outcome.segments;
        result->speaker_count = outcome.speaker_count;
        result->seconds = outcome.seconds;
        copy_array(result->device, outcome.device);
        copy_array(result->fallback_reason, outcome.device_fallback_reason);
        copy_array(result->error, error_text);
    }
    return outcome.ok ? 1 : 0;
}

} // namespace

extern "C" __declspec(dllexport) int voc_rvc_train_gpu_api_version() {
    return VOC_RVC_TRAIN_GPU_API_VERSION;
}

// R13：结构化设备探测。宿主先填 struct_size/api_version；不匹配时不触碰其它字段并返回 0。
extern "C" __declspec(dllexport) int voc_rvc_train_gpu_devices(VocRvcTrainGpuDevices* out) {
    if (out == nullptr || out->struct_size != static_cast<int>(sizeof(VocRvcTrainGpuDevices)) ||
        out->api_version != VOC_RVC_TRAIN_GPU_API_VERSION) {
        return 0;
    }
    out->cuda_available = 0;
    out->cuda_device_count = 0;
    out->cpu_available = 1;
    out->reason[0] = '\0';
    const bool cuda = voc::compute::cuda_available();
    const std::size_t count = cuda ? voc::compute::cuda_device_count() : 0;
    out->cuda_device_count = static_cast<int>(count);
    out->cuda_available = cuda && count > 0 ? 1 : 0;
    if (out->cuda_available == 0) {
        copy_text(out->reason, static_cast<int>(sizeof(out->reason)),
                  "RVC 训练插件已加载，但当前进程没有可用的 CUDA 设备（驱动/显卡不可用或被屏蔽）");
    }
    return out->cuda_available != 0 ? 1 : 0;
}

extern "C" __declspec(dllexport) int voc_rvc_train_gpu_run_v2(const VocRvcTrainGpuOptions* options, void* user,
    VocRvcTrainGpuLogFn log_fn, VocRvcTrainGpuProgressFn progress_fn, VocRvcTrainGpuLossFn loss_fn,
    VocRvcTrainGpuCancelFn cancel_fn, VocRvcTrainGpuResult* result, char* error, int error_size,
    char* model_path, int model_size, char* index_path, int index_size, char* manifest, int manifest_size,
    char* checkpoint_dir, int checkpoint_size, int* segments, int* speaker_count, double* seconds) {
    if (result == nullptr) {
        copy_text(error, error_size, "RVC 训练 GPU v2 调用缺少结果结构（VocRvcTrainGpuResult* 为空），必须与主程序同版本重建");
        return 0;
    }
    return run_training_impl(options, user, log_fn, progress_fn, loss_fn, cancel_fn, result, error,
                             error_size, model_path, model_size, index_path, index_size, manifest, manifest_size,
                             checkpoint_dir, checkpoint_size, segments, speaker_count, seconds);
}

extern "C" __declspec(dllexport) int voc_rvc_train_gpu_run_with_manifest(const VocRvcTrainGpuOptions* options, void* user,
    VocRvcTrainGpuLogFn log_fn, VocRvcTrainGpuProgressFn progress_fn, VocRvcTrainGpuLossFn loss_fn,
    VocRvcTrainGpuCancelFn cancel_fn, VocRvcTrainGpuResult* result, char* error, int error_size,
    char* model_path, int model_size, char* index_path, int index_size, char* manifest, int manifest_size,
    char* checkpoint_dir, int checkpoint_size, int* segments, int* speaker_count, double* seconds, long long* modified) {
    if (result == nullptr) {
        copy_text(error, error_size, "RVC 训练 GPU v2 调用缺少结果结构（VocRvcTrainGpuResult* 为空），必须与主程序同版本重建");
        return 0;
    }
    return run_training_impl(options, user, log_fn, progress_fn, loss_fn, cancel_fn, result, error,
                             error_size, model_path, model_size, index_path, index_size, manifest, manifest_size,
                             checkpoint_dir, checkpoint_size, segments, speaker_count, seconds, modified);
}

// 旧 v1 入口：签名与返回语义保持不变，供旧宿主兼容使用。
extern "C" __declspec(dllexport) int voc_rvc_train_gpu_run(const VocRvcTrainGpuOptions* options, void* user,
    VocRvcTrainGpuLogFn log_fn, VocRvcTrainGpuProgressFn progress_fn, VocRvcTrainGpuLossFn loss_fn,
    VocRvcTrainGpuCancelFn cancel_fn, char* error, int error_size, char* model_path, int model_size,
    char* index_path, int index_size, char* manifest, int manifest_size, char* checkpoint_dir,
    int checkpoint_size, int* segments, int* speaker_count, double* seconds) {
    return run_training_impl(options, user, log_fn, progress_fn, loss_fn, cancel_fn, nullptr, error, error_size,
                             model_path, model_size, index_path, index_size, manifest, manifest_size,
                             checkpoint_dir, checkpoint_size, segments, speaker_count, seconds);
}
} // extern "C++"
