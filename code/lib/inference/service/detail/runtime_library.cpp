#include "lib/inference/service/detail/runtime_library.h"
#include "lib/foundation/paths/fsutil.h"
#include "lib/inference/service/detail/gpu_abi/inference_gpu.h"
#include <windows.h>

namespace voc::gpu {
void ReleaseLibrary::operator()(void *handle) const noexcept { FreeLibrary(static_cast<HMODULE>(handle)); }
bool RuntimeLibrary::pin_for_process() const {
    HMODULE pinned{};
    return handle_ && GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
        reinterpret_cast<LPCWSTR>(handle_.get()), &pinned);
}
const wchar_t* engine_filename(VocInferenceBackend backend) {
    switch (backend) {
    case VOC_INFERENCE_WHISPER: return L"voc_ggml_gpu.dll";
    case VOC_INFERENCE_CT2: return L"voc_ct2_gpu.dll";
    case VOC_INFERENCE_ONNXRUNTIME: return L"voc_onnxruntime_gpu.dll";
    case VOC_INFERENCE_GSV:
    case VOC_INFERENCE_RVC:
    case VOC_INFERENCE_RVC_REALTIME:
    case VOC_INFERENCE_RVC_TRAINING: return L"voc_torch_gpu.dll";
    }
    return nullptr;
}

void* open_engine_backend(VocInferenceBackend backend) {
    const auto filename = engine_filename(backend);
    if (!filename) return nullptr;
    const auto engine = RuntimeLibrary::open(installed_module(filename));
    const auto open = engine.symbol<VocInferenceGpuOpen>("voc_inference_gpu_open");
    return open ? open(VOC_INFERENCE_GPU_ABI, backend) : nullptr;
}

RuntimeLibrary RuntimeLibrary::open_engine(VocInferenceBackend backend) {
    RuntimeLibrary library;
    library.handle_.reset(open_engine_backend(backend));
    return library;
}

RuntimeLibrary RuntimeLibrary::open(const std::filesystem::path &path) {
    RuntimeLibrary lib;
    if (!path.empty()) lib.handle_.reset(LoadLibraryW(path.c_str()));
    return lib;
}
void *RuntimeLibrary::address(const char *name) const {
    return handle_ ? reinterpret_cast<void *>(GetProcAddress(static_cast<HMODULE>(handle_.get()), name))
                   : nullptr;
}
std::filesystem::path override_file(const wchar_t *name) {
    wchar_t path[32768]{};
    const DWORD size = GetEnvironmentVariableW(name, path, static_cast<DWORD>(std::size(path)));
    return size && size < std::size(path) ? std::filesystem::path(path) : std::filesystem::path{};
}
std::filesystem::path installed_module(const wchar_t *filename) { return to_path(exe_directory()) / filename; }
} // namespace voc::gpu
