export module voc.inference.service.whisper.gpu_abi;
import std;

// C ABI between the host and the DLL's CTranslate2 service adapter. All buffers remain
// owned by the caller. The runtime owns the opaque model handle.
export extern "C" {

struct VocCt2ModelInfo {
    int mel_bins;
    char device[16];
    char precision[32];
};

using VocCt2Open = void* (*)(const wchar_t*, const char*, const char*, VocCt2ModelInfo*, char*, std::size_t);
using VocCt2Decode = bool (*)(void*, const float*, const char*, char*, std::size_t, char*, std::size_t, char*, std::size_t);
using VocCt2IsMultilingual = bool (*)(void*);
using VocCt2Close = void (*)(void*);

}

// GGML GPU 模块和 Whisper 服务共用的 C ABI（Windows x64）。
//
// 设计（方案 B）：
//   - 主 exe 只链 CPU 版依赖（libtorch CPU / whisper CPU），启动零 CUDA 依赖；
//   - 有 GPU 的机器上，程序通过服务层按需加载 voc_ggml_gpu.dll
//       模块内部才链 CUDA 版 whisper（ggml-cuda）；
//   - 模块加载失败 / ABI 不匹配 / 无 CUDA 设备 → 自动回退 CPU，不影响启动。
//
// 稳定性：模块内部可以用不同 CUDA/whisper 版本重编，但导出符号与结构体布局必须保持；
//        不兼容时通过 voc_gpu_abi_version() 拒绝加载（主程序回退 CPU）。

export extern "C" {

inline constexpr auto VOC_GPU_ABI_VERSION = 3u;
inline constexpr auto VOC_GPU_CAP_WHISPER = 1u;   // 语音识别（whisper.cpp CUDA）

inline constexpr auto VOC_GPU_TOKEN_TEXT_MAX = 64;

typedef struct VocGpuToken {
    double start;   // 秒
    double end;     // 秒
    char text[VOC_GPU_TOKEN_TEXT_MAX];  // UTF-8，超长截断（保证不劈开多字节字符）
} VocGpuToken;

// ---- 模块信息 ----
 std::uint32_t voc_gpu_abi_version(void);
 std::uint32_t voc_gpu_capabilities(void);
// 0 = 模块可见 CUDA 设备；非 0 = 不可用（返回的错误串在 voc_gpu_last_error）
 int voc_gpu_cuda_available(void);
// 当前设备计算能力（major*10+minor，如 RTX 40 = 89；无 CUDA 设备返回 0）。
// 可选符号；ASR 模块可以导出，主程序不依赖它。
 std::uint32_t voc_gpu_device_capability(void);
 const char* voc_gpu_last_error(void);

// ---- whisper ASR ----
// 返回 0 成功；负数为错误码（错误信息写入 err）。
 int voc_gpu_whisper_create(const char* model_path_utf8, void** out_handle,
                                       char* err, std::size_t err_size);
 void voc_gpu_whisper_free(void* handle);
 int voc_gpu_whisper_using_gpu(void* handle);

// Optional extension for batch transcription. The original exports remain ABI compatible.
typedef int (*VocGpuWhisperStopFn)(void*);
typedef struct VocGpuWhisperDecodeOptions {
    int beam_size;
    int token_timestamps;
    VocGpuWhisperStopFn stop;
    void* stop_context;
} VocGpuWhisperDecodeOptions;

 int voc_gpu_whisper_transcribe_ex(void* handle, const float* mono_16k, int samples,
    const char* language, const VocGpuWhisperDecodeOptions* options,
    char* out_language, std::size_t out_language_size, char* out_text, std::size_t out_text_size, int* out_text_len,
    VocGpuToken* tokens, int max_tokens, int* out_token_count, char* err, std::size_t err_size);
// 输入必须 16 kHz 单声道 float。text/out_text_len 返回整段转写；
// tokens 数组写入 token 级时间戳（可传 nullptr / 0 表示不要）。
// voc_gpu_whisper_transcribe_ex 返回码补充约定：
//   0 成功；-4 文本或语言输出缓冲不足（不因 token 缓冲不足返回 -4）；
//   -5 token 输出缓冲不足：out_token_count 写入所需 token 总数，不写部分 tokens；
//       调用方必须忽略本次尝试已写入的文本/语言等全部输出，扩容后整次重试。
//   其它负数为解码错误，错误文本写入 err。
 int voc_gpu_whisper_transcribe(void* handle, const float* mono_16k, int samples,
                                           const char* language,
                                           char* out_text, std::size_t out_text_size, int* out_text_len,
                                           VocGpuToken* tokens, int max_tokens, int* out_token_count,
                                           char* err, std::size_t err_size);

}
