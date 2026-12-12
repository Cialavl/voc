#include <windows.h>
import std;
import voc.inference.service.runtime;

namespace voc::gpu {
namespace {
using Module = std::unique_ptr<std::remove_pointer_t<HMODULE>, decltype(&FreeLibrary)>;

std::filesystem::path image_path(HMODULE handle) {
    std::wstring path(32768, L'\0');
    const auto n = GetModuleFileNameW(handle, path.data(), static_cast<DWORD>(path.size()));
    if (!n || n >= path.size()) return {};
    path.resize(n);
    return path;
}

const wchar_t* override_variable(VocInferenceBackend backend) {
    switch (backend) {
    case VOC_INFERENCE_WHISPER: return L"VOC_GPU_DLL";
    case VOC_INFERENCE_GSV: return L"GSV_GPU_DLL";
    case VOC_INFERENCE_RVC: return L"VOC_RVC_GPU_DLL";
    case VOC_INFERENCE_RVC_REALTIME: return L"VOC_RVC_REALTIME_GPU_DLL";
    case VOC_INFERENCE_RVC_TRAINING: return L"VOC_RVC_TRAIN_GPU_DLL";
    default: return nullptr;
    }
}

std::filesystem::path override_path(VocInferenceBackend backend) {
    const auto* variable = override_variable(backend);
    if (!variable) return {};
    wchar_t path[32768]{};
    const DWORD n = GetEnvironmentVariableW(variable, path, static_cast<DWORD>(std::size(path)));
    return n && n < std::size(path) ? std::filesystem::path(path) : std::filesystem::path{};
}
}

bool disabled() {
    wchar_t value[2]{};
    const DWORD n = GetEnvironmentVariableW(L"VOC_DISABLE_GPU_MODULE", value, 2);
    return n && !(n == 1 && value[0] == L'0');
}

const wchar_t* engine_filename(VocInferenceBackend backend) {
    switch (backend) {
    case VOC_INFERENCE_FUNASR:
    case VOC_INFERENCE_WHISPER: return L"voc_ggml_gpu.dll";
    case VOC_INFERENCE_CT2: return L"voc_ct2_gpu.dll";
    case VOC_INFERENCE_ONNXRUNTIME: return L"voc_onnxruntime_gpu.dll";
    case VOC_INFERENCE_TORCH_ASR:
    case VOC_INFERENCE_GSV:
    case VOC_INFERENCE_RVC:
    case VOC_INFERENCE_RVC_REALTIME:
    case VOC_INFERENCE_RVC_TRAINING: return L"voc_torch_gpu.dll";
    }
    return nullptr;
}

RuntimeLibrary RuntimeLibrary::open_engine(VocInferenceBackend backend, const std::filesystem::path& hint_dir) {
    const auto* file = engine_filename(backend);
    if (disabled() || !file) return {};
    const auto override = override_path(backend);
    const auto exe = image_path(nullptr);
    std::vector<std::filesystem::path> paths;
    if (!override.empty()) {
        paths.push_back(override);
    } else {
        if (!exe.empty()) paths.push_back(exe.parent_path() / file);
        if (!hint_dir.empty()) paths.push_back(hint_dir / file);
    }
    for (const auto& candidate : paths) {
        std::error_code error;
        const auto absolute = std::filesystem::absolute(candidate, error);
        if (error) continue;
        const DWORD flags = backend == VOC_INFERENCE_ONNXRUNTIME
            ? LOAD_LIBRARY_SEARCH_SYSTEM32 : LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS;
        const Module loaded(LoadLibraryExW(absolute.c_str(), nullptr, flags), FreeLibrary);
        if (!loaded) continue;
        const auto open = reinterpret_cast<VocInferenceGpuOpen>(
            GetProcAddress(loaded.get(), "voc_inference_gpu_open"));
        if (!open) continue;
        Module ref(static_cast<HMODULE>(open(VOC_INFERENCE_GPU_ABI, backend)), FreeLibrary);
        if (!ref || ref.get() != loaded.get()) continue;
        // Torch and ORT can leave worker pools alive after the last model is closed.
        if (backend != VOC_INFERENCE_WHISPER && backend != VOC_INFERENCE_FUNASR && backend != VOC_INFERENCE_CT2) {
            HMODULE pinned{};
            if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
                                    reinterpret_cast<LPCWSTR>(ref.get()), &pinned)) continue;
        }
        RuntimeLibrary result;
        result.handle_ = std::shared_ptr<void>(std::move(ref));
        return result;
    }
    return {};
}

RuntimeLibrary RuntimeLibrary::external_ort(const std::filesystem::path& file) {
    if (disabled() || file.empty()) throw std::runtime_error("外部 ONNX Runtime 未启用");
    Module lib(LoadLibraryExW(std::filesystem::absolute(file).c_str(), nullptr,
                              LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32), FreeLibrary);
    if (!lib) throw std::system_error(GetLastError(), std::system_category(), "加载外部 ONNX Runtime");
    RuntimeLibrary result;
    result.handle_ = std::shared_ptr<void>(std::move(lib));
    return result;
}

std::filesystem::path RuntimeLibrary::path() const {
    return handle_ ? image_path(static_cast<HMODULE>(handle_.get())) : std::filesystem::path{};
}
void* RuntimeLibrary::address(const char* name) const {
    return handle_ ? reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(handle_.get()), name)) : nullptr;
}
} // namespace voc::gpu
