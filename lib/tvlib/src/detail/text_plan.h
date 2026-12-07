#pragma once
// 长文本分段规划（纯文本，不依赖 torch / sentencepiece）。
//
// 背景：DiT 单次生成的上下文 = LT 帧（含参考音 Tp 帧），能生成的语音时长固定；
// 一段文本若超过这个容量，模型会静默裁掉尾部 → 句子被「吃掉」半句。
// 这里把「容量」变成显式约束：
//   * 先按句切；句子超过单段容量时逐级降级（子句 → 词 → 字符），保证不丢字；
//   * 再把语义单元贪心装箱：每段
//       - 预计语音时长 × 语速系数 × 1.05 + 尾帧 <= 单段容量（语音不会被裁尾）
//       - token(参考台词 + 段文本) + EOS <= TL（文字不会被截断）
// 规划与采样器共用 planned_frames()，不会各算一套。
#include "detail/text_split.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace tvlib::detail::text {

// 与模型尺寸共用的常量
inline constexpr double kFrameSeconds = 2048.0 / 24000.0;   // VAE hop / 采样率（≈85.3ms）
inline constexpr double kCapacitySafety = 0.92;             // 规划容量系数（给生成余量留出空间）
inline constexpr double kGenLengthSafety = 1.05;            // 生成时长余量：估价 × 1.05，防止语速偏慢时段尾被裁
inline constexpr std::int64_t kFrameTailMargin = 4;         // 额外尾帧（≈0.34s），VAE 解码后再裁掉尾部静音

// 单段生成帧数：预计语音秒数 × 余量 + 尾帧，夹到 [1, max_frames]。
// 规划（make_plan）与采样（TorchBackend）都走这一个函数，避免两套算法打架。
inline std::int64_t planned_frames(double audio_seconds, std::int64_t max_frames) {
    if (max_frames <= 0) return 0;
    const double max_seconds = static_cast<double>(max_frames) * kFrameSeconds;
    const double spoken = std::min(audio_seconds * kGenLengthSafety, max_seconds);
    const auto frames = static_cast<std::int64_t>(std::llround(spoken / kFrameSeconds)) + kFrameTailMargin;
    return std::clamp<std::int64_t>(frames, 1, max_frames);
}

// 预计时长（含余量）是否能完整落在单段容量内（规划装箱用，避免生成时被 clamp 掉余量）。
inline bool fits_generation(double audio_seconds, std::int64_t max_frames) {
    if (max_frames <= 0) return false;
    const double needed = audio_seconds * kGenLengthSafety + static_cast<double>(kFrameTailMargin) * kFrameSeconds;
    return needed <= static_cast<double>(max_frames) * kFrameSeconds;
}

struct PlanLimits {
    std::int64_t max_latent_frames = 256;   // DiT 上下文帧数 LT
    std::int64_t prompt_frames     = 0;     // 参考音占用的帧数 Tp
    std::int64_t max_text_tokens   = 256;   // 文本 token 上限 TL
    double       speed_ratio       = 1.0;   // 参考音语速系数（相对 0.21s/字）；由调用方按 prompt 实测
};

struct PlannedChunk {
    std::string  text;                  // 该段的台词（UTF-8，保序、不丢字）
    double       seconds = 0.0;         // 预计语音时长（已乘语速系数）
    std::int64_t frames  = 0;           // 交给 DiT 的生成帧数（与采样器同一算法）
};

struct TextPlan {
    std::vector<PlannedChunk> chunks;
    double total_seconds      = 0.0;    // 预计音频总时长（秒）
    double speed_ratio        = 1.0;
    double max_chunk_seconds  = 0.0;    // 单段容量（秒，已乘安全系数）
    int    sentences          = 0;      // 原句数
    int    oversized_sentences = 0;     // 超过单段容量、被拆开的句数
    int    clause_splits      = 0;      // 在子句标点（逗号等）处拆开的次数
    int    hard_splits        = 0;      // 无标点可依、按字符硬切的次数（最后手段）
    int    token_splits       = 0;      // 因 token 超限而对半拆的次数
};

// token 计数器：返回 Encode(参考台词 + " " + text) 的 token 数（含跨边界合并的影响）。
// 由调用方注入 sentencepiece 实现；纯文本测试可传假实现。
using TokenCounter = std::function<std::int64_t(std::string_view text)>;

// 规划分段。保证：
//   * 覆盖全部非空白文本（保序、不丢字）；
//   * 每段都装得下：预计时长（含语速系数）<= 单段容量，token + EOS <= TL；
//   * 尽量整句成段，只在装不下时才拆句（拆点优先标点）。
// 参考音过长（Tp 吃掉几乎全部 LT）时抛 std::runtime_error。
TextPlan make_plan(const PlanLimits& limits, std::string_view gen_text, const TokenCounter& count_tokens);

} // namespace tvlib::detail::text
