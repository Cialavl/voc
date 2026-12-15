// Tiny self-contained project plugin used by backend.loader checks. The same
// source builds three variants through VOC_LOADER_FIXTURE_MODE:
//   0: handshake succeeds; exports fixture_entry and fixture_open_count
//   1: valid DLL without voc_inference_gpu_open (MissingHandshake)
//   2: handshake always rejects with ERROR_NOT_SUPPORTED (AbiOrCapabilityRejected)
#include <windows.h>

#ifndef VOC_LOADER_FIXTURE_MODE
#error "VOC_LOADER_FIXTURE_MODE must be 0 (ok), 1 (no handshake), or 2 (reject)"
#endif

namespace {
#if VOC_LOADER_FIXTURE_MODE == 0
volatile LONG g_open_calls = 0;
int g_module_anchor = 0;
#endif
}

extern "C" __declspec(dllexport) int fixture_entry() { return 4242; }

#if VOC_LOADER_FIXTURE_MODE == 0
extern "C" __declspec(dllexport) void* voc_inference_gpu_open(unsigned abi_version, unsigned backend) {
    InterlockedIncrement(&g_open_calls);
    // Accept only the backends exercised by loader_checks and the current ABI:
    // GSV(2), RVC(3), RVC_REALTIME(4), RVC_TRAINING(6).
    if (abi_version != 1 || (backend != 2 && backend != 3 && backend != 4 && backend != 6)) {
        SetLastError(ERROR_NOT_SUPPORTED);
        return nullptr;
    }
    HMODULE self = nullptr;
    // Match real plugins: return a new native reference to this module.
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
                            reinterpret_cast<LPCWSTR>(&g_module_anchor), &self)) {
        SetLastError(ERROR_MOD_NOT_FOUND);
        return nullptr;
    }
    return self;
}

extern "C" __declspec(dllexport) long fixture_open_count() {
    return InterlockedCompareExchange(&g_open_calls, 0, 0);
}
#elif VOC_LOADER_FIXTURE_MODE == 1
// Intentionally exports no voc_inference_gpu_open.
#elif VOC_LOADER_FIXTURE_MODE == 2
extern "C" __declspec(dllexport) void* voc_inference_gpu_open(unsigned, unsigned) {
    SetLastError(ERROR_NOT_SUPPORTED);
    return nullptr;
}
#else
#error "unknown VOC_LOADER_FIXTURE_MODE"
#endif
