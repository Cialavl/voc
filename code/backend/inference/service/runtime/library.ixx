export module voc.inference.service.runtime;
import std;
export import voc.inference.service.runtime.gpu_abi;
export import voc.inference.service.errors;
// DXGI adapter naming and the CUDA VRAM query are foundation platform utilities
// shared with model/backend diagnostics; re-export keeps existing service-runtime
// callers source compatible. Workflows may import the foundation module directly.
export import voc.foundation.gpu_adapter;

export extern "C++" {
namespace voc::gpu {
bool disabled();
const wchar_t* engine_filename(VocInferenceBackend backend);
// Diagnostic for the most recent open_engine or gpu::entry lookup on this
// thread. A successful open or entry lookup clears it. A failed open or entry
// lookup leaves the concrete reason for this invocation on the calling thread;
// callers can report it instead of collapsing every failure to a generic
// "unavailable" message.
voc::inference::LoadDiagnostic last_load_diagnostic() noexcept;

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

namespace detail {
// Cached lookup used by entry<Abi>(). A module whose handshake succeeds stays
// loaded and is opened only once per backend. A failed open is not cached so a
// later call can retry and report a fresh reason on its own thread. Every
// failed lookup (including a missing export after a successful open) refreshes
// the calling thread's diagnostic; every successful lookup clears it.
void* cached_entry(VocInferenceBackend backend, const char* symbol);
// Records LoadFailure::MissingExport for required exports a caller looked up
// manually after RuntimeLibrary::open_engine succeeded.
void record_missing_exports(const RuntimeLibrary& library, std::span<const char*> symbols);
}

template<class Abi>
auto entry() {
    using Function = typename Abi::Function;
    return reinterpret_cast<Function>(detail::cached_entry(Abi::backend, Abi::name));
}
}
}
