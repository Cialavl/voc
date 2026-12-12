#include "ffmpeg_api.h"
#include <windows.h>
#include <cstdio>

// GPU engines run in the host process. Resolve its versioned C functions only
// when audio is requested, so ABI probes do not need a media runtime.
extern "C" int voc_decode_audio_v1(const char* path, int rate, bool preserve_channels, VocAudioSink sink,
                                   void* user, char* error, size_t capacity) noexcept {
    static const auto decode = reinterpret_cast<decltype(&voc_decode_audio_v1)>(
        GetProcAddress(GetModuleHandleW(nullptr), "voc_decode_audio_v1"));
    if (!decode) {
        std::snprintf(error, capacity, "Host missing voc_decode_audio_v1");
        return -1;
    }
    return decode(path, rate, preserve_channels, sink, user, error, capacity);
}

extern "C" int voc_encode_m4a_v1(const char* path, const float* pcm, int64_t samples, int channels,
                                 int rate, int kbps, const char* codec, int quality,
                                 char* error, size_t capacity) noexcept {
    static const auto encode = reinterpret_cast<decltype(&voc_encode_m4a_v1)>(
        GetProcAddress(GetModuleHandleW(nullptr), "voc_encode_m4a_v1"));
    if (!encode) {
        std::snprintf(error, capacity, "Host missing voc_encode_m4a_v1");
        return -1;
    }
    return encode(path, pcm, samples, channels, rate, kbps, codec, quality, error, capacity);
}
