export module voc.inference.service.runtime;
import std;
export import voc.inference.service.runtime.gpu_abi;

export extern "C++" {
namespace voc::gpu {
bool disabled();
const wchar_t* engine_filename(VocInferenceBackend backend);
struct MemoryInfo {
    bool ok{};
    std::uint64_t free_bytes{};
    std::uint64_t total_bytes{};
};
MemoryInfo query_gpu_memory();
std::string adapter_name(int index);

class RuntimeLibrary {
public:
    // Only project service plugins go through the capability handshake.
    static RuntimeLibrary open_engine(VocInferenceBackend backend, const std::filesystem::path& hint_dir = {});
    static RuntimeLibrary external_ort(const std::filesystem::path& file);
    template<class Function> Function symbol(const char* name) const {
        return reinterpret_cast<Function>(address(name));
    }
    std::filesystem::path path() const;
    explicit operator bool() const { return bool(handle_); }
private:
    void* address(const char* name) const;
    std::shared_ptr<void> handle_;
};

template<class Abi>
auto entry() {
    if (disabled()) return typename Abi::Function{};
    static const auto library = RuntimeLibrary::open_engine(Abi::backend);
    return library.template symbol<typename Abi::Function>(Abi::name);
}
}
}
