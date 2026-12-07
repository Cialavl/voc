#pragma once
// RVC 实时变声 GPU 运行时模块 C ABI（rvc_realtime_gpu.dll）
// 主程序 CPU 静态；实时页选择 CUDA 时动态加载本模块（模块内含实时引擎 + WASAPI/PortAudio 设备宿主），
// 加载失败或无设备时由主程序回退 CPU 实时宿主。
#include <cstdint>

struct VocRvcRealtimeConfigC {
    const char* rvc_root;
    const char* model_path;
    const char* index_path;
    const char* input_device;
    const char* output_device;
    const char* host_api;
    int wasapi_exclusive;
    int use_model_sample_rate;
    int pitch;
    float formant;
    float index_rate;
    float rms_mix;
    float threshold;
    int f0_method;
    double block_ms;
    double crossfade_ms;
    double extra_ms;
    int input_denoise;
    int output_denoise;
    int mode;
    int use_cuda;
    int use_directml_features;
    int device_index;
    const char* fp16_mode;
    int use_cuda_graphs;
    const char* capture_wet;
    const char* capture_dry;
};

struct VocRvcRealtimeLiveC {
    int pitch;
    float formant;
    float index_rate;
    float rms_mix;
    float threshold;
    int f0_method;
    int input_denoise;
    int output_denoise;
    int mode;
};

struct VocRvcRealtimeStatsC {
    int loading;
    int ready;
    int failed;
    char status[256];
    char error[512];
    char input_device[256];
    char output_device[256];
    char device_label[256];
    char f0_name[32];
    char mode_name[64];
    char index_path[1024];
    int sample_rate;
    int block_frames;
    int buffer_frames;
    int capture_bytes;
    int render_bytes;
    int exclusive;
    int cuda;
    int fp16;
    int cuda_graphs;
    std::uint64_t captured_blocks;
    std::uint64_t processed_blocks;
    std::uint64_t rendered_blocks;
    std::uint64_t dropped_blocks;
    std::uint64_t underrun_blocks;
    double last_infer_ms;
    double avg_infer_ms;
    double max_infer_ms;
    double output_latency_ms;
    double algo_latency_ms;
    double elapsed_seconds;
};

typedef void* (*VocRvcRealtimeCreateFn)();
typedef void (*VocRvcRealtimeDestroyFn)(void* handle);
typedef int (*VocRvcRealtimeStartFn)(void* handle, const VocRvcRealtimeConfigC* config, char* error, int error_size);
typedef void (*VocRvcRealtimeStopFn)(void* handle);
typedef int (*VocRvcRealtimeBusyFn)(void* handle);
typedef void (*VocRvcRealtimeUpdateFn)(void* handle, const VocRvcRealtimeLiveC* live);
typedef void (*VocRvcRealtimeStatsFn)(void* handle, VocRvcRealtimeStatsC* stats);
