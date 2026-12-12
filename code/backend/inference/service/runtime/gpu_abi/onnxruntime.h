#pragma once

#include <cstddef>
#include <cstdint>

// V1 exchanges only borrowed buffers, fixed-width fields and opaque handles.
// The owner of each handle also releases it. Never pass STL or ORT objects across the DLL boundary.
inline constexpr std::uint32_t VOC_ORT_SERVICE_ABI = 1;
struct VocOrtError { char message[2048]; };
struct VocOrtOptions {
    const wchar_t* path;
    const void* model;
    std::size_t model_bytes;
    const wchar_t* profile;
    std::int32_t provider, adapter, threads;
};
struct VocOrtInput {
    void* data;
    std::size_t bytes;
    const std::int64_t* shape;
    std::size_t rank;
    std::int32_t type;
};
struct VocOrtOutput {
    void* data;
    const std::int64_t* shape;
    std::size_t rank, elements;
    std::int32_t type;
};
using VocOrtTextSink = int (*)(void*, const char*);
using VocOrtShapeSink = int (*)(void*, const VocOrtOutput*);
struct VocOrtService {
    std::uint32_t abi, size;
    void* (*create)(const char*, VocOrtError*);
    void (*release)(void*);
    const char* (*version)(void*);
    int (*directml)(void*);
    void* (*open)(void*, const VocOrtOptions*, VocOrtError*);
    void (*close)(void*);
    // A non-null key requests metadata. Otherwise enumerate input or output names.
    int (*text)(void*, int, const char*, VocOrtTextSink, void*, VocOrtError*);
    int (*input_info)(void*, std::size_t, VocOrtShapeSink, void*, VocOrtError*);
    // Output shape and data are valid until release_outputs, even if the session closes.
    void* (*run)(void*, const char* const*, const VocOrtInput*, std::size_t,
                 const char* const*, VocOrtOutput*, std::size_t, VocOrtError*);
    void (*release_outputs)(void*);
};
using VocOrtQuery = const VocOrtService* (*)(std::uint32_t);
