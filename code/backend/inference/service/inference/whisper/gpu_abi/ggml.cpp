module;
#include "../detail/token_capacity.h"

module voc.inference.service.whisper.gpu_abi;
import std;
import voc.models.whisper.ggml;
import voc.ggml.cuda_device;

namespace {

namespace ggml = voc::whisper::ggml;
namespace capacity = voc::whisper::client::detail;

thread_local std::string g_last_error;

void set_error(const std::string& message) { g_last_error = message; }

void write_error(char* err, std::size_t err_size) {
    if (err == nullptr || err_size == 0) return;
    const std::size_t n = std::min(err_size - 1, g_last_error.size());
    std::memcpy(err, g_last_error.data(), n);
    err[n] = '\0';
}

struct Handle {
    ggml::Session session;
    bool use_gpu = false;
};

// UTF-8 安全截断：最多 max_bytes 字节，且不切断多字节字符
std::string utf8_truncate(const std::string& text, std::size_t max_bytes) {
    if (text.size() <= max_bytes) return text;
    std::size_t cut = max_bytes;
    while (cut > 0 && (static_cast<unsigned char>(text[cut]) & 0xC0) == 0x80) --cut;
    return text.substr(0, cut);
}

bool copy_text(const std::string& text, char* out, std::size_t out_size, int* out_len,
               const char* label) {
    if (text.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        set_error(std::string(label) + "过长，无法通过 ABI 返回");
        return false;
    }
    if (out_len != nullptr) *out_len = static_cast<int>(text.size());
    if (out == nullptr) return true;
    if (text.size() + 1 > out_size) {
        set_error(std::string(label) + "缓冲太小（需要 " + std::to_string(text.size() + 1) + " 字节）");
        return false;
    }
    std::memcpy(out, text.data(), text.size());
    out[text.size()] = '\0';
    return true;
}

} // namespace

extern "C" {

std::uint32_t voc_gpu_abi_version(void) { return VOC_GPU_ABI_VERSION; }

std::uint32_t voc_gpu_capabilities(void) { return VOC_GPU_CAP_WHISPER; }

int voc_gpu_cuda_available(void) { return voc::gpu::cuda_device_available(g_last_error) ? 0 : 1; }

const char* voc_gpu_last_error(void) { return g_last_error.c_str(); }

int voc_gpu_whisper_create(const char* model_path_utf8, void** out_handle,
                                       char* err, std::size_t err_size) {
    g_last_error.clear();
    if (model_path_utf8 == nullptr || out_handle == nullptr) {
        set_error("参数无效");
        write_error(err, err_size);
        return -1;
    }
    *out_handle = nullptr;

    try {
        const bool use_gpu = voc::gpu::cuda_device_available(g_last_error);
        const auto* bytes = reinterpret_cast<const char8_t*>(model_path_utf8);
        if (auto session = ggml::open(std::filesystem::path(bytes), use_gpu)) {
            *out_handle = new Handle{std::move(session), use_gpu};
            return 0;
        }
        set_error(std::string("无法加载 whisper 模型：") + model_path_utf8);
    } catch (const std::exception& failure) {
        set_error(failure.what());
    }
    write_error(err, err_size);
    return -2;
}

void voc_gpu_whisper_free(void* handle) {
    delete static_cast<Handle*>(handle);
}

int voc_gpu_whisper_using_gpu(void* handle) {
    auto* h = static_cast<Handle*>(handle);
    return (h != nullptr && h->use_gpu) ? 1 : 0;
}

int voc_gpu_whisper_transcribe(void* handle, const float* mono_16k, int samples,
                                           const char* language,
                                           char* out_text, std::size_t out_text_size, int* out_text_len,
                                           VocGpuToken* tokens, int max_tokens, int* out_token_count,
                                           char* err, std::size_t err_size) {
    return voc_gpu_whisper_transcribe_ex(handle, mono_16k, samples, language, nullptr, nullptr, 0,
        out_text, out_text_size, out_text_len, tokens, max_tokens, out_token_count, err, err_size);
}

int voc_gpu_whisper_transcribe_ex(void* handle, const float* mono_16k, int samples,
                                             const char* language, const VocGpuWhisperDecodeOptions* options,
                                             char* out_language, std::size_t out_language_size,
                                             char* out_text, std::size_t out_text_size, int* out_text_len,
                                             VocGpuToken* tokens, int max_tokens, int* out_token_count,
                                             char* err, std::size_t err_size) {
    g_last_error.clear();
    auto* h = static_cast<Handle*>(handle);
    if (h == nullptr || !h->session) {
        set_error("whisper 上下文未初始化");
        write_error(err, err_size);
        return -1;
    }
    if (mono_16k == nullptr || samples <= 0) {
        set_error("待转写音频为空");
        write_error(err, err_size);
        return -1;
    }

    ggml::Decode decode;
    auto abi_options = options ? *options : VocGpuWhisperDecodeOptions{1, 1, nullptr, nullptr};
    decode.beam_size = abi_options.beam_size;
    decode.token_timestamps = abi_options.token_timestamps != 0;
    if (abi_options.stop) {
        decode.stop = [](void* context) {
            const auto& control = *static_cast<const VocGpuWhisperDecodeOptions*>(context);
            return control.stop(control.stop_context) != 0;
        };
        decode.stop_context = &abi_options;
    }

    try {
        voc::whisper::AsrResult result;
        if (!ggml::transcribe(h->session, {mono_16k, static_cast<std::size_t>(samples)},
                              language, decode, result, g_last_error)) {
            write_error(err, err_size);
            return -3;
        }
        if (!copy_text(result.text, out_text, out_text_size, out_text_len, "输出文本") ||
            !copy_text(result.language, out_language, out_language_size, nullptr, "输出语言")) {
            write_error(err, err_size);
            return -4;
        }
        // A caller that asks for tokens must never silently receive a truncated
        // alignment result. -4 is reserved for text/language buffers; token
        // shortage has its own code and reports the required total count so the
        // host can grow and retry without guessing from the error string.
        if (tokens && result.tokens.size() > static_cast<std::size_t>(std::max(0, max_tokens))) {
            if (result.tokens.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
                set_error("token 数量超过 ABI 可表示范围");
                write_error(err, err_size);
                return -3;
            }
            if (out_token_count) *out_token_count = static_cast<int>(result.tokens.size());
            set_error("token 输出缓冲太小（需要 " + std::to_string(result.tokens.size()) + "）");
            write_error(err, err_size);
            return capacity::kAbiTokenBufferTooSmall;
        }
        const auto limited = std::min(result.tokens.size(), static_cast<std::size_t>(std::max(0, max_tokens)));
        const int count = limited > static_cast<std::size_t>(std::numeric_limits<int>::max())
            ? std::numeric_limits<int>::max() : static_cast<int>(limited);
        if (out_token_count) *out_token_count = count;
        if (tokens) {
            for (int i = 0; i < count; ++i) {
                const auto& token = result.tokens[static_cast<std::size_t>(i)];
                tokens[i] = {token.start, token.end, {}};
                const auto clipped = utf8_truncate(token.text, VOC_GPU_TOKEN_TEXT_MAX - 1);
                std::memcpy(tokens[i].text, clipped.data(), clipped.size());
            }
        }
        return 0;
    } catch (const std::exception& failure) {
        set_error(failure.what());
        write_error(err, err_size);
        return -3;
    }
}

} // extern "C"
