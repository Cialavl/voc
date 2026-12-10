#include "lib/workflows/workshop/slicing/align.h"
#include "lib/inference/models/whisper/common/types.h"

#include "lib/foundation/text/text.h"

#include "lib/foundation/text/similarity.h"
#include "lib/foundation/text/text_blocks.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace voc::vocsp {
namespace {

double clamp01(double v) { return std::clamp(v, 0.0, 1.0); }

} // namespace

std::vector<AlignedSegment> align_blocks(const std::vector<std::string>& blocks, const whisper::AsrResult& asr,
                                         const std::vector<SpeechIsland>& islands_in, const AlignOptions& options) {
    std::vector<AlignedSegment> segments;
    if (blocks.empty() || islands_in.empty()) return segments;

    // 给每个岛补上落在其内的 ASR 文本（token 中点归属）
    std::vector<SpeechIsland> islands = islands_in;
    std::vector<std::string> island_text(islands.size());
    for (const auto& token : asr.tokens) {
        const std::string cleaned = clean_for_match(token.text);
        if (cleaned.empty()) continue;
        const double mid = (token.start + token.end) * 0.5;
        for (std::size_t k = 0; k < islands.size(); ++k) {
            if (mid >= islands[k].start && mid < islands[k].end) {
                island_text[k] += cleaned;
                break;
            }
        }
    }

    // 每段期望时长：按有效字数占比分配"有声总时长"
    std::vector<double> block_chars(blocks.size());
    double total_chars = 0.0;
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        block_chars[i] = static_cast<double>(std::max<std::int64_t>(1, count_chars(blocks[i])));
        total_chars += block_chars[i];
    }
    double total_speech = 0.0;
    for (const auto& island : islands) total_speech += island.duration();

    const auto n = static_cast<int>(blocks.size());
    const auto m = static_cast<int>(islands.size());

    // dp[i][j]：前 i 段文本用掉前 j 个语音岛
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> dp(static_cast<std::size_t>(n + 1) * static_cast<std::size_t>(m + 1), inf);
    std::vector<int> take(static_cast<std::size_t>(n + 1) * static_cast<std::size_t>(m + 1), 0);   // 该段吃了几个岛
    auto at = [&](int i, int j) -> double& { return dp[static_cast<std::size_t>(i) * static_cast<std::size_t>(m + 1) + static_cast<std::size_t>(j)]; };
    auto tk = [&](int i, int j) -> int& { return take[static_cast<std::size_t>(i) * static_cast<std::size_t>(m + 1) + static_cast<std::size_t>(j)]; };
    at(0, 0) = 0.0;

    for (int i = 1; i <= n; ++i) {
        const double expected = block_chars[static_cast<std::size_t>(i - 1)] / total_chars * total_speech;
        const std::string cleaned_block = clean_for_match(blocks[static_cast<std::size_t>(i - 1)]);
        for (int j = i; j <= m; ++j) {
            // 允许本段吃掉最后 c 个岛（c=1 为主；c>1 用于文本较长、一句话被停顿切开的情况）
            const int max_take = std::min({j, m - j + i, 4});
            for (int c = 1; c <= max_take; ++c) {
                const int prev = j - c;
                if (prev < i - 1) break;
                if (!std::isfinite(at(i - 1, prev))) continue;

                double duration = 0.0;
                std::string merged_asr;
                for (int k = prev; k < j; ++k) {
                    duration += islands[static_cast<std::size_t>(k)].duration();
                    merged_asr += island_text[static_cast<std::size_t>(k)];
                }
                const double duration_cost = std::min(std::abs(duration - expected) / std::max(expected, 0.1), 3.0);
                double text_cost = 0.0;
                if (!merged_asr.empty() && !cleaned_block.empty())
                    text_cost = 1.0 - sequence_ratio(cleaned_block, merged_asr);
                const double split_penalty = c == 1 ? 0.0 : 0.35 * static_cast<double>(c - 1);
                // 时长是可靠信号（同一说话人语速稳定），ASR 文本会被专名/杂音带偏，因此权重更低
                const double cost = 1.6 * duration_cost + 0.6 * text_cost + split_penalty;

                if (at(i - 1, prev) + cost < at(i, j)) {
                    at(i, j) = at(i - 1, prev) + cost;
                    tk(i, j) = c;
                }
            }
        }
    }

    // 回溯：找到最省的总方案（允许末尾有未分配的岛）
    int best_j = -1;
    double best_cost = inf;
    for (int j = n; j <= m; ++j) {
        if (!std::isfinite(at(n, j))) continue;
        const double tail = static_cast<double>(m - j) * 0.05;   // 末尾多出的岛：轻微惩罚
        if (at(n, j) + tail < best_cost) {
            best_cost = at(n, j) + tail;
            best_j = j;
        }
    }
    if (best_j < 0) return segments;

    std::vector<int> take_count(static_cast<std::size_t>(n), 1);
    int j = best_j;
    for (int i = n; i >= 1; --i) {
        const int c = std::max(1, tk(i, j));
        take_count[static_cast<std::size_t>(i - 1)] = c;
        j -= c;
    }

    segments.reserve(blocks.size());
    int island_index = 0;
    for (int i = 0; i < n; ++i) {
        const int c = take_count[static_cast<std::size_t>(i)];
        const int last = std::min(island_index + c - 1, m - 1);
        AlignedSegment segment;
        segment.index = i;
        segment.text = blocks[static_cast<std::size_t>(i)];
        segment.start = islands[static_cast<std::size_t>(island_index)].start;
        segment.end = islands[static_cast<std::size_t>(last)].end;

        std::string asr_text;
        double span = 0.0;
        for (int k = island_index; k <= last; ++k) {
            asr_text += island_text[static_cast<std::size_t>(k)];
            span += islands[static_cast<std::size_t>(k)].duration();
        }
        const std::string cleaned_block = clean_for_match(segment.text);
        const double text_similarity = (asr_text.empty() || cleaned_block.empty())
                                           ? 0.0
                                           : clamp01(sequence_ratio(cleaned_block, asr_text));
        // 置信度 = 时长贴合 + 文本相似：ASR 认错专名时仍能保住"时长对得上"的片段
        const double expected = block_chars[static_cast<std::size_t>(i)] / total_chars * total_speech;
        const double duration_fit = clamp01(1.0 - std::abs(span - expected) / std::max(expected, 0.5));
        segment.confidence = clamp01(0.4 * duration_fit + 0.6 * text_similarity);

        segments.push_back(std::move(segment));
        island_index = last + 1;
    }

    return segments;
}

} // namespace voc::vocsp