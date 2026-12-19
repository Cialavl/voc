module;
#include <windows.h>
#include <dxgi.h>
#include <wrl/client.h>
module voc.foundation.gpu_adapter;
import std;

namespace voc::gpu {
namespace {
// Pure foundation check mirrored from the inference service loader's
// voc::gpu::disabled(); diagnostics must not depend on the service runtime module.
bool gpu_module_disabled() {
    wchar_t value[2]{};
    const DWORD n = GetEnvironmentVariableW(L"VOC_DISABLE_GPU_MODULE", value, 2);
    return n && !(n == 1 && value[0] == L'0');
}
} // namespace

std::string adapter_name(int index) {
    if (index < 0) return {};
    const std::unique_ptr<std::remove_pointer_t<HMODULE>, decltype(&FreeLibrary)> dxgi(
        LoadLibraryExW(L"dxgi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32), FreeLibrary);
    if (!dxgi) return {};
    using CreateFactory = HRESULT(WINAPI*)(REFIID, void**);
    const auto create = reinterpret_cast<CreateFactory>(GetProcAddress(dxgi.get(), "CreateDXGIFactory1"));
    if (!create) return {};
    Microsoft::WRL::ComPtr<IDXGIFactory1> factory;
    if (FAILED(create(IID_PPV_ARGS(factory.GetAddressOf())))) return {};
    Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
    if (FAILED(factory->EnumAdapters1(static_cast<UINT>(index), adapter.GetAddressOf()))) return {};
    DXGI_ADAPTER_DESC1 description{};
    if (FAILED(adapter->GetDesc1(&description))) return {};
    const auto name = std::filesystem::path(description.Description).u8string();
    return std::string(name.begin(), name.end());
}

MemoryInfo query_gpu_memory() {
    if (gpu_module_disabled()) return {};
    const std::unique_ptr<std::remove_pointer_t<HMODULE>, decltype(&FreeLibrary)> driver(
        LoadLibraryExW(L"nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32), FreeLibrary);
    const auto lib = driver.get();
    if (lib == nullptr) return {};
    // nvcuda.dll 是 CUDA Driver API，不导出 runtime 的 cudaMemGetInfo。
    using CuInitFn = int (*)(unsigned int);
    using CuMemGetInfoFn = int (*)(std::size_t*, std::size_t*);
    const auto cu_init = reinterpret_cast<CuInitFn>(GetProcAddress(lib, "cuInit"));
    auto mem_get_info = reinterpret_cast<CuMemGetInfoFn>(GetProcAddress(lib, "cuMemGetInfo_v2"));
    if (mem_get_info == nullptr)
        mem_get_info = reinterpret_cast<CuMemGetInfoFn>(GetProcAddress(lib, "cuMemGetInfo"));
    if (cu_init == nullptr || mem_get_info == nullptr) {
        return {};
    }
    if (cu_init(0) != 0) {
        return {};
    }
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    const int rc = mem_get_info(&free_bytes, &total_bytes);
    if (rc != 0 || total_bytes == 0) return {};
    MemoryInfo info;
    info.ok = true;
    info.free_bytes = static_cast<std::uint64_t>(free_bytes);
    info.total_bytes = static_cast<std::uint64_t>(total_bytes);
    return info;
}
} // namespace voc::gpu
