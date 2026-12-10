#include "lib/inference/service/whisper/detail/whisper_gpu_client.h"

#include "lib/foundation/paths/fsutil.h"
#include "lib/foundation/text/text.h"
#include "lib/inference/service/whisper/gpu_abi/voc_gpu_api.h"

#include "lib/inference/service/detail/gpu_abi/inference_gpu.h"
#include "lib/inference/service/detail/runtime_library.h"
#include <windows.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace voc::whisper::client {
namespace {

constexpr int kMaxTokens = 8192;
constexpr std::size_t kTextBufferSize = 1 << 20;   // 1 MB，足够整段转写

struct GpuApi {
    uint32_t (*abi_version)() = nullptr;
    uint32_t (*capabilities)() = nullptr;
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
    HMODULE module = nullptr;
    std::string status;
};

std::once_flag g_once;
LoadState g_state;

std::wstring wide(const std::string& utf8) {
    return voc::to_path(utf8).wstring();
}

template <typename T>
void bind(T& fn, HMODULE module, const char* name) {
    fn = reinterpret_cast<T>(GetProcAddress(module, name));
}

void try_load() {
    if (const char* disabled = std::getenv("VOC_DISABLE_GPU_MODULE");
        disabled != nullptr && *disabled != '\0' && std::strcmp(disabled, "0") != 0) {
        g_state.status = "GPU 模块已禁用（VOC_DISABLE_GPU_MODULE）";
        return;
    }

    const char* override_path = std::getenv("VOC_GPU_DLL");
    const bool configured = override_path != nullptr && *override_path != '\0';
    std::string path = configured ? override_path : voc::path_join(voc::exe_directory(), "voc_gpu.dll");
    if (!configured) {
        g_state.module = static_cast<HMODULE>(gpu::open_engine_backend(VOC_INFERENCE_WHISPER));
        if (g_state.module) {
            std::wstring filename(32768, L'\0');
            const auto count = GetModuleFileNameW(g_state.module, filename.data(), static_cast<DWORD>(filename.size()));
            if (count && count < filename.size()) {
                filename.resize(count);
                path = voc::wide_to_utf8(filename);
            }
        }
    }
    if (!g_state.module) {
        if (!voc::path_exists(path)) {
            g_state.status = configured
                ? "找不到指定的 Whisper GPU 模块（" + path + "）"
                : "无法加载 GGML CUDA 模块 voc_ggml_gpu.dll，旧版模块也未找到（" + path + "）";
            return;
        }
        g_state.module = LoadLibraryW(wide(path).c_str());
    }
    if (g_state.module == nullptr) {
        g_state.status = "Whisper GPU 模块加载失败（错误码 " + std::to_string(GetLastError()) + "）";
        return;
    }

    GpuApi api{};
    bind(api.abi_version, g_state.module, "voc_gpu_abi_version");
    bind(api.capabilities, g_state.module, "voc_gpu_capabilities");
    bind(api.cuda_available, g_state.module, "voc_gpu_cuda_available");
    bind(api.last_error, g_state.module, "voc_gpu_last_error");
    bind(api.whisper_create, g_state.module, "voc_gpu_whisper_create");
    bind(api.whisper_free, g_state.module, "voc_gpu_whisper_free");
    bind(api.whisper_using_gpu, g_state.module, "voc_gpu_whisper_using_gpu");
    bind(api.whisper_transcribe, g_state.module, "voc_gpu_whisper_transcribe");
    bind(api.whisper_transcribe_ex, g_state.module, "voc_gpu_whisper_transcribe_ex");
    if (api.abi_version == nullptr || api.capabilities == nullptr || api.whisper_create == nullptr ||
        api.whisper_free == nullptr || api.whisper_using_gpu == nullptr || api.whisper_transcribe == nullptr) {
        g_state.status = "Whisper GPU 模块导出不完整（ABI 不匹配）";
        FreeLibrary(g_state.module);
        g_state.module = nullptr;
        return;
    }
    if (api.abi_version() != VOC_GPU_ABI_VERSION || (api.capabilities() & VOC_GPU_CAP_WHISPER) == 0) {
        g_state.status = "Whisper GPU 模块 ABI 或能力不匹配";
        FreeLibrary(g_state.module);
        g_state.module = nullptr;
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
    std::string buffer(kTextBufferSize, '\0');
    // Legacy ABI always returns token timestamps.
    std::vector<VocGpuToken> raw(options.token_timestamps || !a->whisper_transcribe_ex ? kMaxTokens : 0);
    const auto token_capacity = static_cast<int>(raw.size());
    char err[512] = {};
    int text_len = 0;
    int token_count = 0;
    const int samples = static_cast<int>(mono_16k.size());
    int rc;
    if (a->whisper_transcribe_ex) {
        auto stop = options.stop;
        const VocGpuWhisperDecodeOptions decode{
            options.beam_size, options.token_timestamps ? 1 : 0,
            [](void* context) -> int { return static_cast<std::stop_token*>(context)->stop_requested(); }, &stop};
        char code[16]{};
        rc = a->whisper_transcribe_ex(handle_, mono_16k.data(), samples, language.c_str(), &decode,
                                     code, sizeof(code), buffer.data(), buffer.size(), &text_len,
                                     raw.data(), token_capacity, &token_count, err, sizeof(err));
        result.language = code;
    } else {
        rc = a->whisper_transcribe(handle_, mono_16k.data(), samples,
                                   language.c_str(), buffer.data(), buffer.size(), &text_len,
                                   raw.data(), token_capacity, &token_count, err, sizeof(err));
        result.language = language;
    }
    if (rc != 0) {
        error = err[0] != '\0' ? err : "voc_gpu: 转写失败";
        return false;
    }
    if (text_len < 0 || static_cast<std::size_t>(text_len) >= buffer.size() ||
        token_count < 0 || token_count > token_capacity) {
        error = "Whisper GPU 模块返回了无效的结果长度";
        return false;
    }
    result.text.assign(buffer.data(), static_cast<std::size_t>(text_len));
    result.tokens.reserve(static_cast<std::size_t>(token_count));
    for (int i = 0; i < token_count; ++i) {
        const auto& token = raw[static_cast<std::size_t>(i)];
        result.tokens.push_back({token.text, token.start, token.end});
    }
    return true;
}

} // namespace voc::whisper::client
