#pragma once
#include <cstddef>

// Shared ABI between the service auxiliary ASR host and the Torch GPU plugin.
// Only fixed signatures and borrowed buffers cross the two static LibTorch runtimes.
struct VocAuxAsrV1 {
    using Report = void (*)(void*, const char*, std::size_t);
    void* (*create)(const wchar_t* path, bool cantonese, char* error, std::size_t capacity);
    void (*destroy)(void*);
    void (*cancel)(void*);
    int (*run)(void*, const float*, std::size_t, float*, std::size_t, void*, Report, char*, std::size_t);
};
using VocAuxAsrOpen = const VocAuxAsrV1* (*)();
