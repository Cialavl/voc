#include "lib/training/conversion/rvc/gpu_abi/rvc_train_gpu_api.h"
#include "lib/training/conversion/rvc/training_session.h"

#include <algorithm>
#include <cstring>
#include <string>

namespace {

std::string text_of(const char* value) {
    return value == nullptr ? std::string() : std::string(value);
}

void copy_text(char* dst, int size, const std::string& text) {
    if (dst == nullptr || size <= 0) return;
    const std::size_t n = std::min<std::size_t>(static_cast<std::size_t>(size - 1), text.size());
    std::memcpy(dst, text.data(), n);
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

} // namespace

extern "C" __declspec(dllexport) int voc_rvc_train_gpu_run(const VocRvcTrainGpuOptions* options, void* user,
    VocRvcTrainGpuLogFn log_fn, VocRvcTrainGpuProgressFn progress_fn, VocRvcTrainGpuLossFn loss_fn,
    VocRvcTrainGpuCancelFn cancel_fn, char* error, int error_size, char* model_path, int model_size,
    char* index_path, int index_size, char* manifest, int manifest_size, char* checkpoint_dir,
    int checkpoint_size, int* segments, int* speaker_count, double* seconds) {
    if (options == nullptr) {
        copy_text(error, error_size, "RVC 训练 GPU 模块收到空参数");
        return 0;
    }
    voc::RvcTrainOptions request;
    request.media_path = text_of(options->media_path);
    request.dataset_dir = text_of(options->dataset_dir);
    request.assets_root = text_of(options->assets_root);
    request.base_model = text_of(options->base_model);
    request.discriminator_base = text_of(options->discriminator_base);
    request.output_model = text_of(options->output_model);
    request.epochs = options->epochs;
    request.batch_size = options->batch_size;
    request.learning_rate = options->learning_rate;
    request.max_segments = options->max_segments;
    request.min_seconds = options->min_seconds;
    request.max_seconds = options->max_seconds;
    request.max_minutes = options->max_minutes;
    request.use_cuda = options->use_cuda != 0;
    request.all_cuda_devices = options->all_cuda_devices != 0;
    request.f0_method = text_of(options->f0_method);
    request.save_every_epoch = options->save_every_epoch;
    request.save_latest = options->save_latest != 0;
    request.save_weights = options->save_weights != 0;
    request.amp_init_scale = options->amp_init_scale;
    request.amp_mode = options->amp_mode;
    request.n_process = options->n_process;
    request.feature_devices = text_of(options->feature_devices);
    request.pitch_devices = text_of(options->pitch_devices);
    request.dataset_mode = options->dataset_mode;
    request.single_speaker_id = options->single_speaker_id;
    request.use_gan = options->use_gan != 0;
    request.build_index = options->build_index != 0;
    request.index_nlist = options->index_nlist;
    request.hf_teacher = options->hf_teacher != 0;
    request.hf_weight = options->hf_weight;
    request.official_slicer = options->official_slicer != 0;
    request.index_skip_if_exists = options->index_skip_if_exists != 0;
    request.index_reuse_trained = options->index_reuse_trained != 0;
    request.index_precluster_threshold = options->index_precluster_threshold;
    request.index_precluster_clusters = options->index_precluster_clusters;
    request.index_precluster_max_iter = options->index_precluster_max_iter;
    request.index_precluster_tolerance = options->index_precluster_tolerance;
    request.index_save_total_features = options->index_save_total_features != 0;
    request.outside_index_root = text_of(options->outside_index_root);
    request.index_legacy_alias = options->index_legacy_alias != 0;
    request.checkpoint_dir = text_of(options->checkpoint_dir);
    request.resume = options->resume != 0;
    request.grad_clip = options->grad_clip;
    request.use_amp = options->use_amp != 0;
    request.cache_data_on_device = options->cache_data_on_device != 0;
    request.cache_data_max_mb = options->cache_data_max_mb;
    request.stage = stage_of(options->stage);

    std::stop_source stop;
    if (cancel_fn && cancel_fn(user)) stop.request_stop();
    const auto check_cancel = [&] {
        if (cancel_fn && cancel_fn(user)) stop.request_stop();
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
    if (seconds) *seconds = outcome.seconds;
    if (segments) *segments = outcome.segments;
    if (speaker_count) *speaker_count = outcome.speaker_count;
    copy_text(model_path, model_size, outcome.model_path);
    copy_text(index_path, index_size, outcome.index_path);
    copy_text(manifest, manifest_size, outcome.dataset_manifest);
    copy_text(checkpoint_dir, checkpoint_size, outcome.checkpoint_dir);
    if (!outcome.ok) copy_text(error, error_size, outcome.cancelled ? "已取消" : outcome.error);
    return outcome.ok ? 1 : 0;
}
