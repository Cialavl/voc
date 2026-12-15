#include <windows.h>
import std;
import voc.inference.service.runtime;
import voc.inference.service.errors;

namespace voc::gpu {
namespace {
using Module = std::unique_ptr<std::remove_pointer_t<HMODULE>, decltype(&FreeLibrary)>;
thread_local voc::inference::LoadDiagnostic g_last_load{};

struct EntrySlot {
    std::mutex mutex;
    RuntimeLibrary library;
};
constexpr std::size_t kEntrySlots = static_cast<std::size_t>(VOC_INFERENCE_TORCH_ASR) + 1;
std::array<EntrySlot, kEntrySlots>& entry_slots() {
    static std::array<EntrySlot, kEntrySlots> slots;
    return slots;
}

void note_load(voc::inference::LoadFailure kind, unsigned long win32_error = 0,
               std::filesystem::path candidate = {}, std::string missing_export = {}) {
    g_last_load = {kind, win32_error, std::move(candidate), std::move(missing_export)};
}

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
    g_last_load = {};
    const auto* file = engine_filename(backend);
    if (disabled()) {
        note_load(voc::inference::LoadFailure::Disabled);
        return {};
    }
    if (!file) {
        note_load(voc::inference::LoadFailure::UnknownBackend);
        return {};
    }
    const auto override = override_path(backend);
    const auto exe = image_path(nullptr);
    std::vector<std::filesystem::path> paths;
    if (!override.empty()) {
        paths.push_back(override);
    } else {
        if (!exe.empty()) paths.push_back(exe.parent_path() / file);
        if (!hint_dir.empty()) paths.push_back(hint_dir / file);
    }
    if (paths.empty()) {
        note_load(voc::inference::LoadFailure::NoCandidate);
        return {};
    }
    for (const auto& candidate : paths) {
        std::error_code error;
        const auto absolute = std::filesystem::absolute(candidate, error);
        if (error) {
            note_load(voc::inference::LoadFailure::InvalidCandidate,
                      error.value() > 0 ? static_cast<unsigned long>(error.value()) : 0ul, candidate);
            continue;
        }
        const DWORD flags = backend == VOC_INFERENCE_ONNXRUNTIME
            ? LOAD_LIBRARY_SEARCH_SYSTEM32 : LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS;
        SetLastError(ERROR_SUCCESS);
        const Module loaded(LoadLibraryExW(absolute.c_str(), nullptr, flags), FreeLibrary);
        if (!loaded) {
            note_load(voc::inference::LoadFailure::ModuleLoadFailed, GetLastError(), absolute);
            continue;
        }
        SetLastError(ERROR_SUCCESS);
        const auto open = reinterpret_cast<VocInferenceGpuOpen>(
            GetProcAddress(loaded.get(), "voc_inference_gpu_open"));
        if (!open) {
            note_load(voc::inference::LoadFailure::MissingHandshake, GetLastError(), absolute);
            continue;
        }
        SetLastError(ERROR_SUCCESS);
        Module ref(static_cast<HMODULE>(open(VOC_INFERENCE_GPU_ABI, backend)), FreeLibrary);
        const DWORD open_error = GetLastError();
        if (!ref || ref.get() != loaded.get()) {
            note_load(voc::inference::LoadFailure::AbiOrCapabilityRejected, open_error, absolute);
            continue;
        }
        // Torch and ORT can leave worker pools alive after the last model is closed.
        if (backend != VOC_INFERENCE_WHISPER && backend != VOC_INFERENCE_FUNASR && backend != VOC_INFERENCE_CT2) {
            HMODULE pinned{};
            if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
                                    reinterpret_cast<LPCWSTR>(ref.get()), &pinned)) {
                note_load(voc::inference::LoadFailure::ModuleReferenceFailed, GetLastError(), absolute);
                continue;
            }
        }
        RuntimeLibrary result;
        result.handle_ = std::shared_ptr<void>(std::move(ref));
        g_last_load = {};
        return result;
    }
    return {};
}

voc::inference::LoadDiagnostic last_load_diagnostic() noexcept { return g_last_load; }

namespace detail {
void* cached_entry(VocInferenceBackend backend, const char* symbol) {
    if (disabled()) {
        note_load(voc::inference::LoadFailure::Disabled);
        return nullptr;
    }
    const auto index = static_cast<std::size_t>(backend);
    auto& slots = entry_slots();
    if (index == 0 || index >= slots.size()) {
        (void)RuntimeLibrary::open_engine(backend);
        return nullptr;
    }
    EntrySlot& slot = slots[index];
    std::lock_guard<std::mutex> lock(slot.mutex);
    if (!slot.library) {
        auto library = RuntimeLibrary::open_engine(backend);
        if (!library) return nullptr;
        slot.library = std::move(library);
    }
    if (symbol == nullptr || *symbol == '\0') {
        note_load(voc::inference::LoadFailure::MissingExport, ERROR_PROC_NOT_FOUND, slot.library.path());
        return nullptr;
    }
    SetLastError(ERROR_SUCCESS);
    void* address = slot.library.symbol<void*>(symbol);
    if (address == nullptr) {
        DWORD error = GetLastError();
        if (error == ERROR_SUCCESS) error = ERROR_PROC_NOT_FOUND;
        note_load(voc::inference::LoadFailure::MissingExport, error, slot.library.path(), std::string(symbol));
        return nullptr;
    }
    g_last_load = {};
    return address;
}

void record_missing_exports(const RuntimeLibrary& library, std::span<const char*> symbols) {
    std::string missing;
    for (const char* symbol : symbols) {
        if (symbol == nullptr || *symbol == '\0') continue;
        if (!missing.empty()) missing += ", ";
        missing += symbol;
    }
    if (missing.empty()) return;
    note_load(voc::inference::LoadFailure::MissingExport, ERROR_PROC_NOT_FOUND, library.path(), std::move(missing));
}
} // namespace detail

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
