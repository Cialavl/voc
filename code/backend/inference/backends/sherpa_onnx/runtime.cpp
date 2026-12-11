module;
#include <windows.h>

module voc.inference.backends.sherpa_onnx;
import std;

namespace voc::sherpa_onnx {
Runtime::Runtime(const std::filesystem::path& library)
    : library_(LoadLibraryExW(std::filesystem::absolute(library).c_str(), nullptr,
                             LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS)) {
    if (!library_) throw std::system_error(GetLastError(), std::system_category(), "加载 Sherpa-ONNX");
}
Runtime::~Runtime() { FreeLibrary(static_cast<HMODULE>(library_)); }
Runtime::Procedure Runtime::resolve(const char* name) const {
    const auto function = GetProcAddress(static_cast<HMODULE>(library_), name);
    if (!function) throw std::runtime_error(std::string("Sherpa-ONNX 缺少接口 ") + name);
    return reinterpret_cast<Procedure>(function);
}
}
