// voc_gpu.dll 的 whisper-CUDA 实现（模块内部才链 CUDA whisper / ggml-cuda）。
//
// 主程序通过 gpu/voc_gpu_api.h 的 C ABI 调用；加载失败/无 CUDA 设备时主程序回退 CPU。
// 将来 DiT-CUDA（M2/M3）也放进这个模块，增加 voc_gpu_dit_* 导出即可，ABI 版本 +1。
#include "gpu/voc_gpu_api.h"

#include "gpu/whisper_model_file.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <new>
#include <string>
#include <thread>
#include <vector>

namespace {

thread_local std::string g_last_error;

void set_error(const std::string& message) { g_last_error = message; }

void write_error(char* err, size_t err_size) {
    if (err == nullptr || err_size == 0) return;
    const std::size_t n = std::min(err_size - 1, g_last_error.size());
    std::memcpy(err, g_last_error.data(), n);
    err[n] = '\0';
}

bool cuda_has_device() {
    int count = 0;
    const cudaError_t status = cudaGetDeviceCount(&count);
    if (status != cudaSuccess) {
        set_error(std::string("cudaGetDeviceCount 失败：") + cudaGetErrorString(status));
        return false;
    }
    if (count <= 0) {
        set_error("没有可用的 CUDA 设备");
        return false;
    }
    return true;
}

struct Handle {
    whisper_context* ctx = nullptr;
    bool use_gpu = false;
};

// UTF-8 安全截断：最多 max_bytes 字节，且不切断多字节字符
std::string utf8_truncate(const std::string& text, std::size_t max_bytes) {
    if (text.size() <= max_bytes) return text;
    std::size_t cut = max_bytes;
    while (cut > 0 && (static_cast<unsigned char>(text[cut]) & 0xC0) == 0x80) --cut;
    return text.substr(0, cut);
}

bool copy_text(const std::string& text, char* out, size_t out_size, int* out_len) {
    if (out_len != nullptr) *out_len = static_cast<int>(text.size());
    if (out == nullptr) return true;
    if (text.size() + 1 > out_size) {
        set_error("输出文本缓冲太小（需要 " + std::to_string(text.size() + 1) + " 字节）");
        return false;
    }
    std::memcpy(out, text.data(), text.size());
    out[text.size()] = '\0';
    return true;
}

} // namespace

extern "C" {

VOC_GPU_API uint32_t voc_gpu_abi_version(void) { return VOC_GPU_ABI_VERSION; }

VOC_GPU_API uint32_t voc_gpu_capabilities(void) { return VOC_GPU_CAP_WHISPER; }

VOC_GPU_API int voc_gpu_cuda_available(void) { return cuda_has_device() ? 0 : 1; }

VOC_GPU_API const char* voc_gpu_last_error(void) { return g_last_error.c_str(); }

VOC_GPU_API int voc_gpu_whisper_create(const char* model_path_utf8, void** out_handle,
                                       char* err, size_t err_size) {
    g_last_error.clear();
    if (model_path_utf8 == nullptr || out_handle == nullptr) {
        set_error("参数无效");
        write_error(err, err_size);
        return -1;
    }
    *out_handle = nullptr;

    auto* handle = new (std::nothrow) Handle();
    if (handle == nullptr) {
        set_error("内存不足");
        write_error(err, err_size);
        return -1;
    }

    handle->use_gpu = cuda_has_device();

    whisper_context_params params = whisper_context_default_params();
    params.use_gpu = handle->use_gpu;
    const auto* bytes = reinterpret_cast<const char8_t*>(model_path_utf8);
    handle->ctx = load_whisper_model(std::filesystem::path(bytes), params);
    if (handle->ctx == nullptr) {
        delete handle;
        set_error(std::string("无法加载 whisper 模型：") + model_path_utf8);
        write_error(err, err_size);
        return -2;
    }
    *out_handle = handle;
    return 0;
}

VOC_GPU_API void voc_gpu_whisper_free(void* handle) {
    auto* h = static_cast<Handle*>(handle);
    if (h == nullptr) return;
    if (h->ctx != nullptr) whisper_free(h->ctx);
    delete h;
}

VOC_GPU_API int voc_gpu_whisper_using_gpu(void* handle) {
    auto* h = static_cast<Handle*>(handle);
    return (h != nullptr && h->use_gpu) ? 1 : 0;
}

VOC_GPU_API int voc_gpu_whisper_transcribe(void* handle, const float* mono_16k, int samples,
                                           const char* language,
                                           char* out_text, size_t out_text_size, int* out_text_len,
                                           VocGpuToken* tokens, int max_tokens, int* out_token_count,
                                           char* err, size_t err_size) {
    return voc_gpu_whisper_transcribe_ex(handle, mono_16k, samples, language, nullptr, nullptr, 0,
        out_text, out_text_size, out_text_len, tokens, max_tokens, out_token_count, err, err_size);
}

VOC_GPU_API int voc_gpu_whisper_transcribe_ex(void* handle, const float* mono_16k, int samples,
                                             const char* language, const VocGpuWhisperDecodeOptions* options,
                                             char* out_language, size_t out_language_size,
                                             char* out_text, size_t out_text_size, int* out_text_len,
                                             VocGpuToken* tokens, int max_tokens, int* out_token_count,
                                             char* err, size_t err_size) {
    g_last_error.clear();
    auto* h = static_cast<Handle*>(handle);
    if (h == nullptr || h->ctx == nullptr) {
        set_error("whisper 上下文未初始化");
        write_error(err, err_size);
        return -1;
    }
    if (mono_16k == nullptr || samples <= 0) {
        set_error("待转写音频为空");
        write_error(err, err_size);
        return -1;
    }

    const int beam_size = options ? options->beam_size : 1;
    whisper_full_params params = whisper_full_default_params(beam_size > 1 ?
        WHISPER_SAMPLING_BEAM_SEARCH : WHISPER_SAMPLING_GREEDY);
    params.beam_search.beam_size = beam_size;
    params.print_progress = false;
    params.print_realtime = false;
    params.print_timestamps = false;
    params.token_timestamps = !options || options->token_timestamps != 0;
    params.translate = false;
    params.language = (language != nullptr && language[0] != '\0') ? language : "zh";
    params.n_threads = std::max(1u, std::thread::hardware_concurrency());
    auto control = options ? *options : VocGpuWhisperDecodeOptions{};
    if (control.stop) {
        params.abort_callback = [](void* context) {
            const auto& options = *static_cast<VocGpuWhisperDecodeOptions*>(context);
            return options.stop(options.stop_context) != 0;
        };
        params.abort_callback_user_data = &control;
    }

    const int result = whisper_full(h->ctx, params, mono_16k, samples);
    const bool cancelled = control.stop && control.stop(control.stop_context);
    if (result != 0 || cancelled) {
        set_error(cancelled ? "已取消" : "whisper_full 推理失败");
        write_error(err, err_size);
        return -3;
    }

    std::string text;
    std::vector<VocGpuToken> collected;
    const int segments = whisper_full_n_segments(h->ctx);
    for (int i = 0; i < segments; ++i) {
        if (!params.token_timestamps) {
            if (const char* segment = whisper_full_get_segment_text(h->ctx, i)) text += segment;
            continue;
        }
        const int token_count = whisper_full_n_tokens(h->ctx, i);
        for (int k = 0; k < token_count; ++k) {
            const whisper_token_data data = whisper_full_get_token_data(h->ctx, i, k);
            if (data.id >= whisper_token_eot(h->ctx)) continue;
            const char* token_text = whisper_full_get_token_text(h->ctx, i, k);
            if (token_text == nullptr || token_text[0] == '\0') continue;
            text += token_text;
            VocGpuToken token{};
            token.start = static_cast<double>(data.t0) * 0.01;
            token.end = static_cast<double>(data.t1) * 0.01;
            const std::string clipped = utf8_truncate(token_text, VOC_GPU_TOKEN_TEXT_MAX - 1);
            std::memcpy(token.text, clipped.data(), clipped.size());
            token.text[clipped.size()] = '\0';
            collected.push_back(token);
        }
    }

    if (!copy_text(text, out_text, out_text_size, out_text_len)) {
        write_error(err, err_size);
        return -4;
    }
    const char* detected = whisper_lang_str(whisper_full_lang_id(h->ctx));
    if (!copy_text(detected ? detected : "", out_language, out_language_size, nullptr)) {
        write_error(err, err_size);
        return -4;
    }
    if (out_token_count != nullptr) {
        const int n = static_cast<int>(collected.size());
        *out_token_count = std::min(n, max_tokens > 0 ? max_tokens : 0);
    }
    if (tokens != nullptr && max_tokens > 0) {
        const int n = std::min(static_cast<int>(collected.size()), max_tokens);
        std::memcpy(tokens, collected.data(), sizeof(VocGpuToken) * static_cast<size_t>(n));
    }
    return 0;
}

} // extern "C"
