#pragma once
#include <stddef.h>
#include <stdint.h>

// The host owns FFmpeg. GPU callers copy samples before the callback returns,
// so no allocation or exception crosses a /MT module boundary.
using VocAudioSink = bool (*)(void*, const float*, int frames, int channels, int rate,
                              uint32_t mask, int source_channels) noexcept;
extern "C" int voc_decode_audio_v1(const char* path, int rate, bool preserve_channels, VocAudioSink sink,
                                   void* user, char* error, size_t capacity) noexcept;
extern "C" int voc_encode_m4a_v1(const char* path, const float* pcm, int64_t samples, int channels,
                                 int rate, int kbps, const char* codec, int quality,
                                 char* error, size_t capacity) noexcept;
