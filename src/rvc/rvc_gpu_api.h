#pragma once
// RVC GPU 运行时模块 C ABI（rvc_gpu.dll）
// 主程序保持 CPU 静态链接；仅当设置选择 CUDA/自动时尝试加载本模块，
// 模块内部使用 CUDA 版 lib/rvc，加载失败由主程序回退 CPU。
#include <cstdint>

struct VocRvcGpuOptions {
    const char* input_wav;
    const char* output_wav;
    const char* rvc_root;
    const char* model_path;
    const char* index_path;
    int pitch;
    float index_rate;
    float protect;
    float rms_mix;
    int resample_sr;
    int sid;
    const char* f0_method;
    int output_format;
    int bitrate_kbps;
    int use_cuda;
    int automatic_device;
    int use_directml;
    int device_index;
    const char* fp16_mode;
};

typedef void (*VocRvcGpuLogFn)(void* user, const char* text, int level);
typedef void (*VocRvcGpuProgressFn)(void* user, float fraction, const char* stage);
typedef int (*VocRvcGpuCancelFn)(void* user);

// 同步转换：内部自建 RvcRunner 线程并泵送日志/进度；返回 1 成功，0 失败。
typedef int (*VocRvcGpuConvertFn)(const VocRvcGpuOptions* options, void* user,
    VocRvcGpuLogFn log_fn, VocRvcGpuProgressFn progress_fn, VocRvcGpuCancelFn cancel_fn,
    char* error, int error_size, char* out_path, int out_path_size,
    float* audio_seconds, double* elapsed_seconds);
