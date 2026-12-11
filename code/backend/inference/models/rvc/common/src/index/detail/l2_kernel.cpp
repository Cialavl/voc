#include <cstdint>

import std;
import rvc.index.detail.l2_kernel;
import rvc.engine;

#if defined(_M_X64) || defined(_M_AMD64) || defined(__SSE2__)
#include <emmintrin.h>

namespace rvc::index::detail {

float l2_squared(const float* x, const float* y, int64_t d) noexcept {
    __m128 acc0 = _mm_setzero_ps();
    __m128 acc1 = _mm_setzero_ps();
    int64_t i = 0;
    for (; i + 8 <= d; i += 8) {
        const __m128 diff0 = _mm_sub_ps(_mm_loadu_ps(x + i), _mm_loadu_ps(y + i));
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(diff0, diff0));
        const __m128 diff1 = _mm_sub_ps(_mm_loadu_ps(x + i + 4), _mm_loadu_ps(y + i + 4));
        acc1 = _mm_add_ps(acc1, _mm_mul_ps(diff1, diff1));
    }
    // lane 合并：(acc0 + acc1)[j] = sum(i % 8 == j)
    const __m128 lanes = _mm_add_ps(acc0, acc1);
    // 树形水平合并：lane0 = (p0 + p4) + (p2 + p6)，lane1 = (p1 + p5) + (p3 + p7)
    const __m128 swapped = _mm_shuffle_ps(lanes, lanes, _MM_SHUFFLE(1, 0, 3, 2));
    const __m128 pairs = _mm_add_ps(lanes, swapped);
    __m128 total = _mm_add_ss(pairs, _mm_shuffle_ps(pairs, pairs, _MM_SHUFFLE(0, 0, 0, 1)));
    // 尾巴：faiss 的标量循环，从已归约结果继续顺序累加（保持同样的舍入次序）。
    for (; i < d; ++i) {
        const __m128 diff = _mm_sub_ss(_mm_load_ss(x + i), _mm_load_ss(y + i));
        total = _mm_add_ss(total, _mm_mul_ss(diff, diff));
    }
    return _mm_cvtss_f32(total);
}

}  // namespace rvc::index::detail

#else

namespace rvc::index::detail {

float l2_squared(const float* x, const float* y, int64_t d) noexcept {
    float partial[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    int64_t i = 0;
    for (; i + 8 <= d; i += 8) {
        for (int lane = 0; lane < 8; ++lane) {
            const float diff = x[i + lane] - y[i + lane];
            partial[lane] += diff * diff;
        }
    }
    float total = ((partial[0] + partial[4]) + (partial[2] + partial[6])) +
                  ((partial[1] + partial[5]) + (partial[3] + partial[7]));
    for (; i < d; ++i) {
        const float diff = x[i] - y[i];
        total += diff * diff;
    }
    return total;
}

}  // namespace rvc::index::detail

#endif
