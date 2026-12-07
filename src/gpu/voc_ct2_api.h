#pragma once

#include <stddef.h>

// C ABI between voc's static CRT and the CTranslate2 runtime. All buffers remain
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

#ifdef VOC_CT2_STATIC
// Static-link bridge: the same C ABI is compiled directly into voc.exe.
__declspec(dllexport) void* voc_ct2_open_v1(const wchar_t* path, const char* device, const char* precision,
                                           VocCt2ModelInfo* info, char* error, size_t error_size);
__declspec(dllexport) bool voc_ct2_decode_v1(void* handle, const float* mel, const char* requested_language,
                                            char* language, size_t language_size, char* text, size_t text_size,
                                            char* error, size_t error_size);
__declspec(dllexport) bool voc_ct2_decode_for_routing_v1(void* handle, const float* mel, const char* requested_language,
                                                        char* language, size_t language_size, char* text, size_t text_size,
                                                        char* error, size_t error_size);
__declspec(dllexport) bool voc_ct2_is_multilingual_v1(void* handle);
__declspec(dllexport) void voc_ct2_close_v1(void* handle);
#endif

}
