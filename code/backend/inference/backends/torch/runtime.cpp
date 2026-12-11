module;
#include <ATen/Parallel.h>
#include <windows.h>

module voc.inference.backends.torch.runtime;
import std;

namespace voc::torch_backend {
namespace {
std::optional<std::string> env_value(const char* key) {
    char* buffer = nullptr;
    std::size_t size = 0;
    if (_dupenv_s(&buffer, &size, key) != 0 || !buffer) return std::nullopt;
    const std::unique_ptr<char, decltype(&std::free)> value(buffer, &std::free);
    return std::string(value.get());
}

void configure_openmp_wait() {
    // Set the defaults before the first parallel region and honor caller overrides.
    if (!env_value("OMP_WAIT_POLICY")) _putenv_s("OMP_WAIT_POLICY", "passive");
    if (!env_value("KMP_BLOCKTIME")) _putenv_s("KMP_BLOCKTIME", "0");
    if (const auto module = GetModuleHandleW(L"libiomp5md.dll")) {
        if (const auto set_blocktime = reinterpret_cast<void (*)(int)>(GetProcAddress(module, "kmp_set_blocktime"))) {
            const auto value = env_value("KMP_BLOCKTIME");
            set_blocktime(value ? std::atoi(value->c_str()) : 0);
        }
    }
}
}

void configure_cpu_runtime(int threads, int interop_threads) {
    configure_openmp_wait();
    static std::once_flag once;
    std::call_once(once, [threads, interop_threads] {
        at::set_num_threads(threads);
        at::set_num_interop_threads(interop_threads);
    });
}
}
