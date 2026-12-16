export module voc.training.conversion.rvc.gpu_abi.rvc_train_gpu_api;
import std;

export extern "C++" {

// RVC 训练 GPU 运行时模块 C ABI（voc_torch_gpu.dll）
// 主程序 CPU 静态；训练选择 CUDA/自动时加载本模块，失败回退 CPU。
//
// R13/R22（与 R01 同向的版本化契约，但不改动既有 v1 结构/导出布局）：
//   * voc_rvc_train_gpu_api_version() 返回 VOC_RVC_TRAIN_GPU_API_VERSION；宿主先协商版本再取导出。
//   * voc_rvc_train_gpu_devices() 结构化探测实际可用 CUDA 设备（不再让宿主靠日志前缀猜设备）。
//   * voc_rvc_train_gpu_run_v2() 在原 v1 参数后追加版本化 VocRvcTrainGpuResult*，回传实际执行设备、
//     回退原因、有效/跳过/待累积更新计数、交付性与“已完成提交/已停止(取消)/失败”状态。
//     结果结构首两个字段固定为 struct_size/api_version；接收方先校验 sizeof 与常量，不匹配时在
//     触碰其它字段之前返回明确错误（旧插件/旧宿主混用必须报“接口版本不兼容，需同版本重建”）。
//   * 旧导出 voc_rvc_train_gpu_run 保留原签名供旧宿主使用（内部与 v2 共用执行体）。

inline constexpr int VOC_RVC_TRAIN_GPU_API_VERSION = 2;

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

// —— R13：结构化设备探测 ——
struct VocRvcTrainGpuDevices {
    int struct_size;        // 宿主填 sizeof(VocRvcTrainGpuDevices)
    int api_version;        // 宿主填 VOC_RVC_TRAIN_GPU_API_VERSION
    int cuda_available;     // 1 = 当前进程确有可用 CUDA 设备
    int cuda_device_count;  // 可用 CUDA 卡数
    int cpu_available;      // 恒 1（CPU 训练由主程序内建路径提供）
    char reason[256];       // cuda_available=0 时的原因（UTF-8）
};
typedef int (*VocRvcTrainGpuDevicesFn)(VocRvcTrainGpuDevices* out);
typedef int (*VocRvcTrainGpuVersionFn)();

// —— R13/R07/R22：v2 结构化训练结果（版本化，跨 DLL 传递）——
struct VocRvcTrainGpuResult {
    int struct_size;          // 宿主填 sizeof(VocRvcTrainGpuResult)；插件校验后填写其余字段
    int api_version;          // 宿主填 VOC_RVC_TRAIN_GPU_API_VERSION
    int status;               // 0=失败 1=已完成提交 2=已停止（取消）
    int cancel_requested;     // 1=宿主已请求取消（即使最终完成提交也保留）
    int used_cuda;            // 1=实际在 CUDA 上执行
    int device_index;         // 实际使用的 CUDA 卡号；CPU/未知 = -1
    int effective_updates;    // 本次实际执行的 optimizer.step() 次数
    int skipped_updates;      // 本次因非有限梯度被 AMP GradScaler 跳过的更新次数
    int pending_gradients;    // 结束时已累积但尚未 step 的批次数
    int deliverable;          // 1=产出可交付产物；0=未发布（仅诊断断点/失败/取消）
    int no_effective_update;  // 1=训练零有效更新（未发布推理权重）
    int segments;
    int speaker_count;
    double seconds;
    char device[64];          // 实际执行设备："cuda:0" / "cuda" / "cpu"
    char fallback_reason[256];// 从 CUDA 回退 CPU 的结构化原因（未回退为空）
    char error[1024];         // 失败/取消原因（UTF-8）
};

typedef int (*VocRvcTrainGpuRunV2Fn)(const VocRvcTrainGpuOptions* options, void* user,
    VocRvcTrainGpuLogFn log_fn, VocRvcTrainGpuProgressFn progress_fn, VocRvcTrainGpuLossFn loss_fn,
    VocRvcTrainGpuCancelFn cancel_fn, VocRvcTrainGpuResult* result, char* error, int error_size,
    char* model_path, int model_size, char* index_path, int index_size, char* manifest, int manifest_size,
    char* checkpoint_dir, int checkpoint_size, int* segments, int* speaker_count, double* seconds);

// 可选 v2 扩展。时间戳是加载清单时 file_time_type 的原生 tick，0 表示不可关联。
typedef int (*VocRvcTrainGpuRunWithManifestFn)(const VocRvcTrainGpuOptions* options, void* user,
    VocRvcTrainGpuLogFn log_fn, VocRvcTrainGpuProgressFn progress_fn, VocRvcTrainGpuLossFn loss_fn,
    VocRvcTrainGpuCancelFn cancel_fn, VocRvcTrainGpuResult* result, char* error, int error_size,
    char* model_path, int model_size, char* index_path, int index_size, char* manifest, int manifest_size,
    char* checkpoint_dir, int checkpoint_size, int* segments, int* speaker_count, double* seconds, long long* modified);

}
