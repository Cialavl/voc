export module voc.inference.service.detail.runtime_library;
import std;
export import voc.inference.service.detail.gpu_abi.inference_gpu;

export extern "C++" {

namespace voc::gpu {

struct ReleaseLibrary { void operator()(void* handle) const noexcept; };
struct RuntimeLibrary {
    static RuntimeLibrary open(const std::filesystem::path& file);
    static RuntimeLibrary open_engine(VocInferenceBackend backend);
    template<class Function> Function symbol(const char* name) const {
        return reinterpret_cast<Function>(address(name));
    }
    // Torch/ORT plugins own process-wide worker pools. Their DLL detach handlers
    // must not run under FreeLibrary while those workers are still alive.
    bool pin_for_process() const;
    explicit operator bool() const { return handle_ != nullptr; }
private:
    void* address(const char* name) const;
    std::unique_ptr<void, ReleaseLibrary> handle_;
};

// Each model family declares its file, override variable and typed ABI entry.
// The returned reference belongs to the caller.
void* open_engine_backend(VocInferenceBackend backend);
const wchar_t* engine_filename(VocInferenceBackend backend);
std::filesystem::path override_file(const wchar_t* variable);
std::filesystem::path installed_module(const wchar_t* filename);
template<class Abi>
auto entry() {
    struct Binding { RuntimeLibrary library; typename Abi::Function function{}; };
    static const Binding binding = [] {
        const auto engine = installed_module(engine_filename(Abi::backend));
        for (const auto& path : {override_file(Abi::variable), engine, installed_module(Abi::file)}) {
            auto library = path == engine ? RuntimeLibrary::open_engine(Abi::backend) : RuntimeLibrary::open(path);
            if (auto fn = library.template symbol<typename Abi::Function>(Abi::name); fn && library.pin_for_process())
                return Binding{std::move(library), fn};
        }
        return Binding{};
    }();
    return binding.function;
}
}

}
