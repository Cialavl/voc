// ============================================================================
// gsv/gpu_abi.h —— gsv_gpu.dll 的 C ABI（GUI 通过 LoadLibrary 动态调用）
//
// 目的：把 libtorch CUDA / cublas / cudnn 等依赖从主 exe 挪进本 DLL。
// 主 exe（CPU 版）只在用户选择 CUDA 时才加载本 DLL；加载失败/无 GPU 时回退 CPU 引擎。
//
// 线程模型：gsv_gpu_run() 是阻塞调用（内部 load → prepare_reference → generate），
// 调用方应放到自己的后台线程；进度/日志通过回调上报，取消通过 cancelled 回调轮询。
// ============================================================================
#pragma once

#include <cstdint>
#include <limits>

#if defined(_WIN32) && defined(gsv_gpu_EXPORTS)
#define GSV_GPU_EXPORT extern "C" __declspec(dllexport)
#else
#define GSV_GPU_EXPORT extern "C"
#endif

struct GsvGpuRequest {
    const char* models_dir;   // UTF-8
    const char* ref_wav;
    const char* ref_text;
    const char* text;
    const char* ref_lang;     // zh / en
    const char* text_lang;
    const char* split_method; // cut0..cut5
    const char* out_wav;
    double speed;
    std::int64_t seed;
    std::int64_t top_k;
};

enum class GsvGpuPrecision : std::int32_t { Auto, On, Off };

struct GsvGpuOptions {
    double top_p = 1.0;
    double temperature = 1.0;
    double repetition_penalty = 1.35;
    double fragment_interval = 0.3;
    double cfg_rate = std::numeric_limits<double>::quiet_NaN();
    std::int64_t sample_steps = 0;
    GsvGpuPrecision precision = GsvGpuPrecision::Auto;
};

struct GsvGpuWeights {
    const char* gpt = nullptr;          // UTF-8, optional
    const char* sovits = nullptr;
    const char* sovits_base = nullptr;
};

// level: 0 info / 1 stage / 3 warning / 4 error / 5 success（与 voc 日志级别一致）
typedef void (*GsvGpuLogFn)(void* user, int level, const char* utf8_message);
// stage: 0=loading 1=preparing 2=synthesizing 3=saving 4=done 5=failed 6=cancelled
typedef void (*GsvGpuProgressFn)(void* user, int stage, int percent);
// 返回非 0 表示请求取消（协作式，段边界生效）
typedef int (*GsvGpuCancelledFn)(void* user);
typedef void (*GsvGpuChunkFn)(void* user, int index, int count, double seconds);
// PCM 整形为单声道 int16，缓冲区只在回调期间有效。末块 last 为 1。
typedef void (*GsvGpuAudioFn)(void* user, const std::int16_t* pcm, std::uint64_t count, int rate, int last);

struct GsvGpuAdvancedOptions {
    const char* cache_dit_mode = nullptr;
    std::int64_t batch_size = 1;
    double batch_threshold = 0.75;
    std::int64_t cache_dit_front_blocks = -1;
    double cache_dit_threshold = 0.02;
    std::int64_t cache_dit_warmup = 8;
    std::int64_t cache_dit_downsample = 4;
    std::int32_t split_bucket = 1;
    std::int32_t return_fragment = 0;
    std::int32_t use_flash_attention = 1;
    std::int32_t use_cuda_graph = 0;
    GsvGpuChunkFn chunk = nullptr;
    GsvGpuAudioFn audio = nullptr;
};

GSV_GPU_EXPORT int gsv_gpu_api_version();
GSV_GPU_EXPORT int gsv_gpu_available();
GSV_GPU_EXPORT void* gsv_gpu_create();
GSV_GPU_EXPORT void gsv_gpu_destroy(void* handle);
GSV_GPU_EXPORT int gsv_gpu_load_weights(void* handle, const char* models_dir, GsvGpuPrecision precision,
                                        const GsvGpuWeights* weights, GsvGpuLogFn log_fn, void* user);
// 返回：0 成功 / 1 取消 / 负数失败
GSV_GPU_EXPORT int gsv_gpu_run(void* handle, const GsvGpuRequest* request, GsvGpuLogFn log_fn,
                               GsvGpuProgressFn progress_fn, GsvGpuCancelledFn cancelled_fn, void* user);

// 原有 gsv_gpu_run 保留默认参数语义和 v1 请求布局。
GSV_GPU_EXPORT int gsv_gpu_run_v2(void* handle, const GsvGpuRequest* request, const GsvGpuOptions* options,
                                  GsvGpuLogFn log_fn, GsvGpuProgressFn progress_fn,
                                  GsvGpuCancelledFn cancelled_fn, void* user);
GSV_GPU_EXPORT int gsv_gpu_run_v3(void* handle, const GsvGpuRequest* request, const GsvGpuOptions* options,
                                 const GsvGpuWeights* weights, GsvGpuLogFn log_fn,
                                 GsvGpuProgressFn progress_fn, GsvGpuCancelledFn cancelled_fn, void* user);

GSV_GPU_EXPORT int gsv_gpu_run_v4(void* handle, const GsvGpuRequest* request, const GsvGpuOptions* options,
                                 const GsvGpuWeights* weights, const GsvGpuAdvancedOptions* advanced,
                                 GsvGpuLogFn log_fn, GsvGpuProgressFn progress_fn,
                                 GsvGpuCancelledFn cancelled_fn, void* user);

GSV_GPU_EXPORT int gsv_gpu_run_v5(void* handle, const GsvGpuRequest* request, const GsvGpuOptions* options,
                                 const GsvGpuWeights* weights, const GsvGpuAdvancedOptions* advanced, int semantic_streaming,
                                 GsvGpuLogFn log_fn, GsvGpuProgressFn progress_fn,
                                 GsvGpuCancelledFn cancelled_fn, void* user);
