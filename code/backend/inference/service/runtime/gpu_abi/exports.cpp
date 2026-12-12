module;

#include <windows.h>

module voc.inference.service.runtime.gpu_abi;
import std;

extern "C++" {
namespace {

bool contains_backend(std::uint32_t backend) noexcept {
    switch (backend) {
#ifdef VOC_GPU_HAS_TORCH_ASR
    case VOC_INFERENCE_TORCH_ASR:
#endif
#ifdef VOC_GPU_HAS_FUNASR
    case VOC_INFERENCE_FUNASR:
#endif
#ifdef VOC_GPU_HAS_WHISPER
    case VOC_INFERENCE_WHISPER:
#endif
#ifdef VOC_GPU_HAS_GSV
    case VOC_INFERENCE_GSV:
#endif
#ifdef VOC_GPU_HAS_RVC
    case VOC_INFERENCE_RVC:
#endif
#ifdef VOC_GPU_HAS_RVC_REALTIME
    case VOC_INFERENCE_RVC_REALTIME:
#endif
#ifdef VOC_GPU_HAS_CT2
    case VOC_INFERENCE_CT2:
#endif
#ifdef VOC_GPU_HAS_RVC_TRAINING
    case VOC_INFERENCE_RVC_TRAINING:
#endif
#ifdef VOC_GPU_HAS_ONNXRUNTIME
    case VOC_INFERENCE_ONNXRUNTIME:
#endif
        return true;
    default:
        return false;
    }
}

bool can_load(const wchar_t* name) noexcept {
    if (GetModuleHandleW(name)) return true;
    const auto module = LoadLibraryW(name);
    if (!module) return false;
    FreeLibrary(module);
    return true;
}

bool has_cuda_runtime(std::uint32_t backend) noexcept {
    if (backend == VOC_INFERENCE_CT2) return true;
    if (backend == VOC_INFERENCE_ONNXRUNTIME) return can_load(L"DirectML.dll");
    if (!can_load(L"nvcuda.dll") || !can_load(L"cublas64_13.dll")) return false;
    if (backend == VOC_INFERENCE_FUNASR) return can_load(L"cublasLt64_13.dll");
    const std::array torch_dependencies{
        L"cublasLt64_13.dll", L"cudnn64_9.dll", L"cufft64_12.dll",
        L"cusparse64_12.dll", L"cusolver64_12.dll", L"nvrtc64_130_0.dll"};
    return backend == VOC_INFERENCE_WHISPER || std::ranges::all_of(torch_dependencies, can_load);
}

int module_anchor;

} // namespace

extern "C" __declspec(dllexport)
void* voc_inference_gpu_open(std::uint32_t abi_version, std::uint32_t backend) noexcept {
    if (abi_version != VOC_INFERENCE_GPU_ABI || !contains_backend(backend) || !has_cuda_runtime(backend))
        return nullptr;
    HMODULE module{};
    // Acquire a reference for the same image that owns the selected exports.
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
                            reinterpret_cast<LPCWSTR>(&module_anchor), &module))
        return nullptr;
    return module;
}
} // extern "C++"
