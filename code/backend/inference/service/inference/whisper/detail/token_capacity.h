#pragma once

#include <algorithm>
#include <cstdint>
#include <string>

// Private host-side policy for Whisper GPU token output capacity. Kept header-only
// so the retry/growth rules can be checked without the inference modules or a GPU.
namespace voc::whisper::client::detail {

// Negative return codes of voc_gpu_whisper_transcribe[_ex].
// -4: text or language output buffer is too small; never retried as tokens.
// -5: token output buffer is too small; the ABI writes the required total token
//     count through out_token_count, without copying a partial token array.
inline constexpr int kAbiTextBufferTooSmall = -4;
inline constexpr int kAbiTokenBufferTooSmall = -5;

// Historical initial allocation. A single VocGpuToken is 80 bytes, so the hard
// cap below bounds the raw token array at 20 MiB (262144 * 80).
inline constexpr int kInitialTokenCapacity = 8192;
inline constexpr int kMaxTokenCapacity = 1 << 18;
inline constexpr int kMaxTokenGrowthRetries = 3;

struct TokenCapacityPlan {
    bool retry = false;
    int next_capacity = 0;
    std::string error;
};

// current_capacity: token buffer size of the attempt that just failed.
// required_tokens: out_token_count returned with -5 (the total count needed).
// retries_done: growth retries already performed; the initial attempt is 0.
inline TokenCapacityPlan plan_token_capacity_retry(int current_capacity, int required_tokens, int retries_done) {
    if (current_capacity < 0 || retries_done < 0) {
        return {false, 0, "Whisper GPU token 容量状态无效"};
    }
    if (required_tokens <= 0) {
        return {false, 0, "Whisper GPU 模块返回了无效的 token 所需数量"};
    }
    if (required_tokens <= current_capacity) {
        return {false, 0, "Whisper GPU 模块在 token 缓冲容量足够时仍报告容量不足（需要 " +
                              std::to_string(required_tokens) + "，当前 " + std::to_string(current_capacity) + "）"};
    }
    if (required_tokens > kMaxTokenCapacity) {
        return {false, 0, "Whisper GPU 输出需要 " + std::to_string(required_tokens) +
                              " 个 token，超过安全上限 " + std::to_string(kMaxTokenCapacity)};
    }
    if (retries_done >= kMaxTokenGrowthRetries) {
        return {false, 0, "Whisper GPU token 输出缓冲不足（需要 " + std::to_string(required_tokens) +
                              " 个，当前容量 " + std::to_string(current_capacity) +
                              "，已重试 " + std::to_string(retries_done) + " 次）"};
    }
    // required_tokens > current_capacity and both are int, so the growth is
    // strict and cannot overflow; the upper bound keeps the result <= int max.
    const auto doubled = static_cast<std::int64_t>(current_capacity) * 2;
    const auto next = static_cast<int>(std::min<std::int64_t>(
        std::max<std::int64_t>(doubled, required_tokens), kMaxTokenCapacity));
    if (next <= current_capacity || next < required_tokens) {
        return {false, 0, "Whisper GPU token 缓冲扩容计算无效"};
    }
    return {true, next, {}};
}

} // namespace voc::whisper::client::detail
