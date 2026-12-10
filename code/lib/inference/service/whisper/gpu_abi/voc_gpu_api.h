#pragma once
// GGML GPU 模块和 Whisper 服务共用的 C ABI（Windows x64）。
//
// 设计（方案 B）：
//   - 主 exe 只链 CPU 版依赖（libtorch CPU / whisper CPU），启动零 CUDA 依赖；
//   - 有 GPU 的机器上，程序按需 LoadLibrary("voc_gpu.dll")：
//       模块内部才链 CUDA 版 whisper（ggml-cuda）；
//   - 模块加载失败 / ABI 不匹配 / 无 CUDA 设备 → 自动回退 CPU，不影响启动。
//
// 稳定性：模块内部可以用不同 CUDA/whisper 版本重编，但导出符号与结构体布局必须保持；
//        不兼容时通过 voc_gpu_abi_version() 拒绝加载（主程序回退 CPU）。
#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#  if defined(VOC_GPU_BUILD)
#    define VOC_GPU_API __declspec(dllexport)
#  else
#    define VOC_GPU_API
#  endif
#else
#  define VOC_GPU_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define VOC_GPU_ABI_VERSION 3u
#define VOC_GPU_CAP_WHISPER 1u   // 语音识别（whisper.cpp CUDA）

#define VOC_GPU_TOKEN_TEXT_MAX 64

typedef struct VocGpuToken {
    double start;   // 秒
    double end;     // 秒
    char text[VOC_GPU_TOKEN_TEXT_MAX];  // UTF-8，超长截断（保证不劈开多字节字符）
} VocGpuToken;

// ---- 模块信息 ----
VOC_GPU_API uint32_t voc_gpu_abi_version(void);
VOC_GPU_API uint32_t voc_gpu_capabilities(void);
// 0 = 模块可见 CUDA 设备；非 0 = 不可用（返回的错误串在 voc_gpu_last_error）
VOC_GPU_API int voc_gpu_cuda_available(void);
// 当前设备计算能力（major*10+minor，如 RTX 40 = 89；无 CUDA 设备返回 0）。
// 可选符号；ASR 模块可以导出，主程序不依赖它。
VOC_GPU_API uint32_t voc_gpu_device_capability(void);
VOC_GPU_API const char* voc_gpu_last_error(void);

// ---- whisper ASR ----
// 返回 0 成功；负数为错误码（错误信息写入 err）。
VOC_GPU_API int voc_gpu_whisper_create(const char* model_path_utf8, void** out_handle,
                                       char* err, size_t err_size);
VOC_GPU_API void voc_gpu_whisper_free(void* handle);
VOC_GPU_API int voc_gpu_whisper_using_gpu(void* handle);

// Optional extension for batch transcription. The original exports remain ABI compatible.
typedef int (*VocGpuWhisperStopFn)(void*);
typedef struct VocGpuWhisperDecodeOptions {
    int beam_size;
    int token_timestamps;
    VocGpuWhisperStopFn stop;
    void* stop_context;
} VocGpuWhisperDecodeOptions;

VOC_GPU_API int voc_gpu_whisper_transcribe_ex(void* handle, const float* mono_16k, int samples,
    const char* language, const VocGpuWhisperDecodeOptions* options,
    char* out_language, size_t out_language_size, char* out_text, size_t out_text_size, int* out_text_len,
    VocGpuToken* tokens, int max_tokens, int* out_token_count, char* err, size_t err_size);
// 输入必须 16 kHz 单声道 float。text/out_text_len 返回整段转写；
// tokens 数组写入 token 级时间戳（可传 nullptr / 0 表示不要）。
VOC_GPU_API int voc_gpu_whisper_transcribe(void* handle, const float* mono_16k, int samples,
                                           const char* language,
                                           char* out_text, size_t out_text_size, int* out_text_len,
                                           VocGpuToken* tokens, int max_tokens, int* out_token_count,
                                           char* err, size_t err_size);

#ifdef __cplusplus
}
#endif
