#include "token_capacity.h"

import std;
import voc.inference.service.runtime.gpu_abi;
import voc.inference.service.runtime;
import voc.inference.service.whisper.detail;
import voc.inference.service.whisper.gpu_abi;

import voc.foundation.paths;
import voc.foundation.text;

namespace voc::whisper::client {
namespace {

namespace capacity = detail;

constexpr std::size_t kTextBufferSize = 1 << 20;   // 1 MB，足够整段转写

struct GpuApi {
    std::uint32_t (*abi_version)() = nullptr;
    std::uint32_t (*capabilities)() = nullptr;
    int (*cuda_available)() = nullptr;
    const char* (*last_error)() = nullptr;
    int (*whisper_create)(const char*, void**, char*, size_t) = nullptr;
    void (*whisper_free)(void*) = nullptr;
    int (*whisper_using_gpu)(void*) = nullptr;
    int (*whisper_transcribe)(void*, const float*, int, const char*, char*, size_t, int*, VocGpuToken*,
                              int, int*, char*, size_t) = nullptr;
    decltype(&voc_gpu_whisper_transcribe_ex) whisper_transcribe_ex = nullptr;
};

struct LoadState {
    bool available = false;
    GpuApi api{};
    gpu::RuntimeLibrary module;
    std::string status;
};

std::once_flag g_once;
LoadState g_state;

template <typename T>
void bind_export(T& fn, const gpu::RuntimeLibrary& module, const char* name) {
    fn = module.symbol<T>(name);
}

void try_load() {
    g_state.module = gpu::RuntimeLibrary::open_engine(VOC_INFERENCE_WHISPER);
    if (!g_state.module) {
        g_state.status = gpu::disabled() ? "GPU 模块已禁用（VOC_DISABLE_GPU_MODULE）" :
            "无法加载 Whisper GPU 服务：" + voc::inference::describe(gpu::last_load_diagnostic());
        return;
    }
    const auto path = voc::wide_to_utf8(g_state.module.path().wstring());
    GpuApi api{};
    bind_export(api.abi_version, g_state.module, "voc_gpu_abi_version");
    bind_export(api.capabilities, g_state.module, "voc_gpu_capabilities");
    bind_export(api.cuda_available, g_state.module, "voc_gpu_cuda_available");
    bind_export(api.last_error, g_state.module, "voc_gpu_last_error");
    bind_export(api.whisper_create, g_state.module, "voc_gpu_whisper_create");
    bind_export(api.whisper_free, g_state.module, "voc_gpu_whisper_free");
    bind_export(api.whisper_using_gpu, g_state.module, "voc_gpu_whisper_using_gpu");
    bind_export(api.whisper_transcribe, g_state.module, "voc_gpu_whisper_transcribe");
    bind_export(api.whisper_transcribe_ex, g_state.module, "voc_gpu_whisper_transcribe_ex");
    if (api.abi_version == nullptr || api.capabilities == nullptr || api.whisper_create == nullptr ||
        api.whisper_free == nullptr || api.whisper_using_gpu == nullptr || api.whisper_transcribe == nullptr) {
        g_state.status = "Whisper GPU 模块导出不完整（ABI 不匹配）";
        g_state.module = {};
        return;
    }
    if (api.abi_version() != VOC_GPU_ABI_VERSION || (api.capabilities() & VOC_GPU_CAP_WHISPER) == 0) {
        g_state.status = "Whisper GPU 模块 ABI 或能力不匹配";
        g_state.module = {};
        return;
    }

    g_state.api = api;
    g_state.available = true;
    std::string info = "GPU 模块已加载：" + path;
    if (api.cuda_available != nullptr && api.cuda_available() != 0) {
        const char* err = (api.last_error != nullptr) ? api.last_error() : nullptr;
        g_state.status = "GPU 模块 CUDA 不可用（" + std::string(err ? err : "未知原因") + "）";
    } else {
        g_state.status = std::move(info);
    }
}

const GpuApi* api() {
    std::call_once(g_once, try_load);
    return g_state.available ? &g_state.api : nullptr;
}

} // namespace

bool gpu_whisper_available() { return api() != nullptr; }
bool gpu_whisper_extended_available() {
    const auto* loaded = api();
    return loaded && loaded->whisper_transcribe_ex;
}

std::string gpu_whisper_status() {
    std::call_once(g_once, try_load);
    return g_state.status;
}

GpuWhisper::~GpuWhisper() { reset(); }

void GpuWhisper::reset() {
    if (handle_ != nullptr) {
        if (const GpuApi* a = api(); a != nullptr) a->whisper_free(handle_);
        handle_ = nullptr;
    }
}

bool GpuWhisper::create(const std::string& model_path, std::string& error) {
    reset();
    const GpuApi* a = api();
    if (a == nullptr) {
        error = gpu_whisper_status();
        return false;
    }
    char err[512] = {};
    void* handle = nullptr;
    const int rc = a->whisper_create(model_path.c_str(), &handle, err, sizeof(err));
    if (rc != 0) {
        error = err[0] != '\0' ? err : "voc_gpu: whisper 初始化失败";
        return false;
    }
    handle_ = handle;
    return true;
}

bool GpuWhisper::using_gpu() const {
    const GpuApi* a = api();
    if (a == nullptr || handle_ == nullptr) return false;
    return a->whisper_using_gpu(handle_) != 0;
}

bool GpuWhisper::transcribe(std::span<const float> mono_16k, const std::string& language,
                            AsrResult& result, std::string& error,
                            const WhisperDecodeOptions& options) const {
    const GpuApi* a = api();
    if (a == nullptr || handle_ == nullptr) {
        error = gpu_whisper_status();
        return false;
    }
    if (mono_16k.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        error = "待转写音频超过长度上限";
        return false;
    }
    const bool extended = a->whisper_transcribe_ex != nullptr;
    // The legacy ABI always returns token timestamps; the extended ABI only does
    // so when asked. Tokens are accumulated locally and committed with text and
    // language only after a complete successful attempt.
    const bool want_tokens = options.token_timestamps || !extended;
    std::string buffer(kTextBufferSize, '\0');
    std::vector<VocGpuToken> raw(want_tokens ? static_cast<std::size_t>(capacity::kInitialTokenCapacity) : 0);
    int token_capacity = want_tokens ? capacity::kInitialTokenCapacity : 0;
    int retries_done = 0;
    const int samples = static_cast<int>(mono_16k.size());
    for (;;) {
        // Nothing written by a failed or superseded attempt may reach result.
        std::fill(buffer.begin(), buffer.end(), '\0');
        if (want_tokens) std::fill(raw.begin(), raw.end(), VocGpuToken{});
        VocGpuToken* const token_out = want_tokens && !raw.empty() ? raw.data() : nullptr;
        const int token_arg_capacity = token_out != nullptr ? token_capacity : 0;
        char err[512] = {};
        char code[16] = {};
        int text_len = 0;
        int token_count = 0;
        int rc;
        if (extended) {
            auto stop = options.stop;
            const VocGpuWhisperDecodeOptions decode{
                options.beam_size, options.token_timestamps ? 1 : 0,
                [](void* context) -> int { return static_cast<std::stop_token*>(context)->stop_requested(); }, &stop};
            rc = a->whisper_transcribe_ex(handle_, mono_16k.data(), samples, language.c_str(), &decode,
                                         code, sizeof(code), buffer.data(), buffer.size(), &text_len,
                                         token_out, token_arg_capacity, &token_count, err, sizeof(err));
        } else {
            rc = a->whisper_transcribe(handle_, mono_16k.data(), samples,
                                       language.c_str(), buffer.data(), buffer.size(), &text_len,
                                       token_out, token_arg_capacity, &token_count, err, sizeof(err));
        }
        if (rc == capacity::kAbiTokenBufferTooSmall) {
            // Only the dedicated token-shortage code is retryable. -4 means the
            // text or language buffer was too small and is reported as an error
            // below, never mistaken for token growth.
            if (!want_tokens) {
                error = "Whisper GPU 模块在未请求 token 时报告了 token 输出缓冲不足";
                return false;
            }
            if (options.stop.stop_requested()) {
                error = "已取消";
                return false;
            }
            const auto plan = capacity::plan_token_capacity_retry(token_capacity, token_count, retries_done);
            if (!plan.retry) {
                error = plan.error;
                return false;
            }
            token_capacity = plan.next_capacity;
            raw.assign(static_cast<std::size_t>(token_capacity), VocGpuToken{});
            ++retries_done;
            continue;
        }
        if (rc != 0) {
            if (rc == capacity::kAbiTextBufferTooSmall) {
                error = err[0] != '\0' ? err : "Whisper GPU 文本或语言输出缓冲不足";
            } else {
                error = err[0] != '\0' ? err : "voc_gpu: 转写失败";
            }
            return false;
        }
        if (text_len < 0 || static_cast<std::size_t>(text_len) >= buffer.size() ||
            token_count < 0 || token_count > token_arg_capacity ||
            (!want_tokens && token_count != 0)) {
            error = "Whisper GPU 模块返回了无效的结果长度";
            return false;
        }
        // Stage every output, including bounded token text copies, before touching
        // result. Its other fields (for example seconds) stay untouched.
        std::string staged_text(buffer.data(), static_cast<std::size_t>(text_len));
        std::vector<AsrToken> staged_tokens;
        if (want_tokens) {
            staged_tokens.reserve(static_cast<std::size_t>(token_count));
            for (int i = 0; i < token_count; ++i) {
                const auto& token = raw[static_cast<std::size_t>(i)];
                const auto* const end = std::find(token.text, token.text + VOC_GPU_TOKEN_TEXT_MAX, '\0');
                staged_tokens.push_back({std::string(token.text, static_cast<std::size_t>(end - token.text)),
                                         token.start, token.end});
            }
        }
        std::string staged_language;
        if (extended) {
            const auto* const end = std::find(code, code + sizeof(code), '\0');
            staged_language.assign(code, static_cast<std::size_t>(end - code));
        } else {
            staged_language = language;
        }
        result.text = std::move(staged_text);
        result.tokens = std::move(staged_tokens);
        result.language = std::move(staged_language);
        return true;
    }
}

} // namespace voc::whisper::client
