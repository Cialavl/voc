#pragma once
#include <cstdint>

namespace gsv::pipeline {
// V5 cache layout is contiguous [batch, capacity, heads, 32]. Q, K and V
// share a strided projection. The caller owns the output and capture scratch.
struct FlashCacheBuffers {
    void *query, *key, *value, *key_cache, *value_cache, *output;
    int* lengths;
    void *lse, *lse_partial, *output_partial;
    std::int64_t projection_stride;
    int batch, capacity, heads, splits;
};
using FlashKernel = const char* (*)(const FlashCacheBuffers*, void*) noexcept;
}
