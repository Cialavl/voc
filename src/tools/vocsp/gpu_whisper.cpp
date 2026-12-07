#include "tools/vocsp/gpu_whisper.h"
#include "tools/vocsp/asr_whisper.h"

#include "core/fsutil.h"
#include "gpu/voc_gpu_api.h"

#include <windows.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace voc::vocsp {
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
    bool tried = false;
    bool available = false;
    GpuApi api{};
    HMODULE module = nullptr;
    std::string status;
    std::string path;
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
    g_state.tried = true;

    if (const char* disabled = std::getenv("VOC_DISABLE_GPU_MODULE");
        disabled != nullptr && *disabled != '\0' && std::strcmp(disabled, "0") != 0) {
        g_state.status = "GPU 模块已禁用（VOC_DISABLE_GPU_MODULE）";
        return;
    }

    std::string path;
    if (const char* override_path = std::getenv("VOC_GPU_DLL"); override_path != nullptr && *override_path != '\0')
        path = override_path;
    else
        path = voc::path_join(voc::exe_directory(), "voc_gpu.dll");
    g_state.path = path;

    if (!voc::path_exists(path)) {
        g_state.status = "未找到 voc_gpu.dll（" + path + "），使用 CPU";
        return;
    }

    g_state.module = LoadLibraryW(wide(path).c_str());
    if (g_state.module == nullptr) {
        g_state.status = "voc_gpu.dll 加载失败（错误码 " + std::to_string(GetLastError()) +
                         "；通常是缺少 CUDA 运行库），使用 CPU";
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
        g_state.status = "voc_gpu.dll 导出不完整（ABI 不匹配），使用 CPU";
        FreeLibrary(g_state.module);
        g_state.module = nullptr;
        return;
    }
    if (api.abi_version() != VOC_GPU_ABI_VERSION || (api.capabilities() & VOC_GPU_CAP_WHISPER) == 0) {
        g_state.status = "voc_gpu.dll ABI/能力不匹配（模块版本过旧？），使用 CPU";
        FreeLibrary(g_state.module);
        g_state.module = nullptr;
        return;
    }

    g_state.api = api;
    g_state.available = true;
    std::string info = "GPU 模块已加载：" + path;
    if (api.cuda_available != nullptr && api.cuda_available() != 0) {
        const char* err = (api.last_error != nullptr) ? api.last_error() : nullptr;
        g_state.status = "GPU 模块已加载，但 CUDA 不可用（" + std::string(err ? err : "未知原因") + "），ASR 走 CPU";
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

bool GpuWhisper::transcribe(const std::vector<float>& mono_16k, const std::string& language,
                            std::string& text, std::vector<GpuWhisperToken>& tokens,
                            std::string& error, std::string& detected_language,
                            const WhisperDecodeOptions& options) const {
    const GpuApi* a = api();
    if (a == nullptr || handle_ == nullptr) {
        error = gpu_whisper_status();
        return false;
    }
    std::string buffer(kTextBufferSize, '\0');
    std::vector<VocGpuToken> raw(static_cast<std::size_t>(kMaxTokens));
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
                                     raw.data(), kMaxTokens, &token_count, err, sizeof(err));
        detected_language = code;
    } else {
        rc = a->whisper_transcribe(handle_, mono_16k.data(), samples,
                                   language.c_str(), buffer.data(), buffer.size(), &text_len,
                                   raw.data(), kMaxTokens, &token_count, err, sizeof(err));
        detected_language = language;
    }
    if (rc != 0) {
        error = err[0] != '\0' ? err : "voc_gpu: 转写失败";
        return false;
    }
    text.assign(buffer.data(), static_cast<std::size_t>(std::max(0, text_len)));
    tokens.clear();
    tokens.reserve(static_cast<std::size_t>(std::max(0, token_count)));
    for (int i = 0; i < token_count; ++i) {
        GpuWhisperToken token;
        token.text = raw[static_cast<std::size_t>(i)].text;
        token.start = raw[static_cast<std::size_t>(i)].start;
        token.end = raw[static_cast<std::size_t>(i)].end;
        tokens.push_back(std::move(token));
    }
    return true;
}

} // namespace voc::vocsp
