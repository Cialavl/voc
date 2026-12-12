export module voc.training.conversion.rvc.gpu_abi.rvc_train_gpu_api;
import std;

export extern "C++" {

// RVC 训练 GPU 运行时模块 C ABI（voc_torch_gpu.dll）
// 主程序 CPU 静态；训练选择 CUDA/自动时加载本模块，失败回退 CPU。

struct VocRvcTrainGpuOptions {
    const char* media_path;
    const char* dataset_dir;
    const char* assets_root;
    const char* base_model;
    const char* discriminator_base;
    const char* output_model;
    int epochs;
    int batch_size;
    float learning_rate;
    int max_segments;
    double min_seconds;
    double max_seconds;
    int max_minutes;
    int use_cuda;
    int all_cuda_devices;
    const char* f0_method;
    int save_every_epoch;
    int save_latest;
    int save_weights;
    float amp_init_scale;
    int amp_mode;
    int n_process;
    const char* feature_devices;
    const char* pitch_devices;
    int dataset_mode;
    int single_speaker_id;
    int use_gan;
    int build_index;
    int index_nlist;
    int hf_teacher;
    float hf_weight;
    int official_slicer;
    int index_skip_if_exists;
    int index_reuse_trained;
    int index_precluster_threshold;
    int index_precluster_clusters;
    int index_precluster_max_iter;
    double index_precluster_tolerance;
    int index_save_total_features;
    const char* outside_index_root;
    int index_legacy_alias;
    const char* checkpoint_dir;
    int resume;
    double grad_clip;
    int use_amp;
    int cache_data_on_device;
    int cache_data_max_mb;
    int stage;
};

typedef void (*VocRvcTrainGpuLogFn)(void* user, const char* text, int level);
typedef void (*VocRvcTrainGpuProgressFn)(void* user, const char* stage, float fraction, int epoch, int epochs);
typedef void (*VocRvcTrainGpuLossFn)(void* user, long long step, float loss, float mel_loss);
typedef int (*VocRvcTrainGpuCancelFn)(void* user);

typedef int (*VocRvcTrainGpuRunFn)(const VocRvcTrainGpuOptions* options, void* user,
    VocRvcTrainGpuLogFn log_fn, VocRvcTrainGpuProgressFn progress_fn, VocRvcTrainGpuLossFn loss_fn,
    VocRvcTrainGpuCancelFn cancel_fn, char* error, int error_size, char* model_path, int model_size,
    char* index_path, int index_size, char* manifest, int manifest_size, char* checkpoint_dir,
    int checkpoint_size, int* segments, int* speaker_count, double* seconds);

}
