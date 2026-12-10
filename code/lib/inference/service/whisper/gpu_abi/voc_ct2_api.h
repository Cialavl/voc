#pragma once

#include <stddef.h>

// C ABI between the host and the DLL's CTranslate2 service adapter. All buffers remain
// owned by the caller. The runtime owns the opaque model handle.
extern "C" {

struct VocCt2ModelInfo {
    int mel_bins;
    char device[16];
    char precision[32];
};

using VocCt2Open = void* (*)(const wchar_t*, const char*, const char*, VocCt2ModelInfo*, char*, size_t);
using VocCt2Decode = bool (*)(void*, const float*, const char*, char*, size_t, char*, size_t, char*, size_t);
using VocCt2IsMultilingual = bool (*)(void*);
using VocCt2Close = void (*)(void*);

}
