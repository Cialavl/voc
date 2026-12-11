module;
#include <torch/types.h>
#include <windows.h>
#include <objbase.h>

module rvc.io;
import std;

extern "C++" {
namespace rvc::io {
bool write_pymss_m4a(const std::filesystem::path& path, const torch::Tensor& interleaved,
                     int sample_rate, int kbps, const M4aOptions& options) {
    using Encode = int (*)(const char*, const float*, int64_t, int, int, int, const char*, int, char*, size_t);
    static const auto encode = []() -> Encode {
        std::wstring host(32768, L'\0');
        const auto count = GetModuleFileNameW(nullptr, host.data(), static_cast<DWORD>(host.size()));
        if (!count || count == host.size()) throw std::runtime_error("Cannot locate PyMSS host");
        host.resize(count);
        auto dll = std::filesystem::path(host).parent_path() / L"media" / L"rvc_m4a.dll";
        if (!std::filesystem::is_regular_file(dll)) return nullptr;
        const auto module = LoadLibraryExW(dll.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!module) throw std::system_error(GetLastError(), std::system_category(), "Load rvc_m4a.dll");
        const auto fn = reinterpret_cast<Encode>(GetProcAddress(module, "rvc_encode_m4a_v1"));
        if (!fn) { FreeLibrary(module); throw std::runtime_error("Incompatible PyMSS M4A encoder"); }
        return fn;
    }();
    if (!encode) {
        if (options.codec != "aac") throw std::invalid_argument("M4A encoder unavailable: " + options.codec);
        return false;
    }
    if (interleaved.dim() != 2 || interleaved.size(0) == 0 || interleaved.size(1) < 1 || interleaved.size(1) > 2)
        throw std::invalid_argument("Expected mono or stereo audio for M4A");
    auto pcm = interleaved.to(at::kCPU, at::kFloat).contiguous();
    GUID id{};
    wchar_t guid[39]{};
    if (FAILED(CoCreateGuid(&id)) || !StringFromGUID2(id, guid, 39)) throw std::runtime_error("Create M4A temporary name");
    const auto temporary = std::filesystem::absolute(path).parent_path() / (std::wstring(guid) + L".tmp");
    struct Cleanup {
        const std::filesystem::path& file;
        ~Cleanup() { std::error_code ignored; std::filesystem::remove(file, ignored); }
    } cleanup{temporary};
    std::array<char, 256> error{};
    const auto utf8 = temporary.u8string();
    if (encode(reinterpret_cast<const char*>(utf8.c_str()), pcm.data_ptr<float>(), pcm.size(0),
               static_cast<int>(pcm.size(1)), sample_rate, kbps, options.codec.c_str(), options.aac_at_quality,
               error.data(), error.size()) < 0)
        throw std::runtime_error("M4A " + options.codec + ": " + error.data());
    if (!MoveFileExW(temporary.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING))
        throw std::system_error(GetLastError(), std::system_category(), "Publish M4A audio");
    return true;
}
}
} // extern "C++"
