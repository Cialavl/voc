// ============================================================================
// gsv_cpp —— src/pipeline/batch_plan.hpp
//
// 批量推理的「文本 chunk 分组」纯逻辑，逐行复刻官方
// GPT_SoVITS/TTS_infer_pack/TTS.py::to_batch（:956-1069）：
//   * split_bucket=True：按 len(norm_text) 升序排序，再用
//       score = batch[(pos_end-pos)//2] / (batch.mean()+1e-8)
//     做贪心切批：score >= threshold 或批内仅 1 条才收下，否则批尾 -1 继续试。
//   * split_bucket=False：按原顺序每 batch_size 条一组。
//
// 该分组只影响 T2S 的批采样；VITS/CFM 对 v5 仍是逐条串行（官方同样如此）。
// 不做任何模型/张量操作，可单测。
// ============================================================================
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace gsv::pipeline {

struct BatchGroup {
    // 原 chunk 下标（batch 内顺序 == 该 vector 顺序；split_bucket 时按长度升序）
    std::vector<std::size_t> indices;
};

struct BatchPlanOptions {
    int batch_size = 1;         // 官方 batch_size（<1 视为 1）
    double threshold = 0.75;    // 官方 batch_threshold
    bool split_bucket = true;   // 官方 split_bucket
};

// norm_lengths[i] = 第 i 个文本 chunk 的 len(norm_text)（官方 to_batch 用它做分桶）
// 返回值覆盖 [0, n) 的每个下标恰好一次；vector 顺序 = 处理顺序（官方 batch_index_list 顺序）。
std::vector<BatchGroup> plan_text_batches(const std::vector<std::int64_t>& norm_lengths,
                                          const BatchPlanOptions& options);

// 官方 TTS.py:1071-1087::recovery_order 的等价：把「按 batch 处理顺序」的结果还原为原下标顺序。
// batches.size() 必须等于 groups.size()，且 batches[b].size() == groups[b].indices.size()。
template <typename T>
std::vector<T> recovery_order(const std::vector<std::vector<T>>& batches,
                              const std::vector<BatchGroup>& groups) {
    std::size_t total = 0;
    for (const BatchGroup& group : groups) total += group.indices.size();
    std::vector<T> ordered;
    ordered.reserve(total);
    for (std::size_t b = 0; b < groups.size(); ++b) {
        const BatchGroup& group = groups[b];
        for (std::size_t j = 0; j < group.indices.size(); ++j) {
            const std::size_t target = group.indices[j];
            if (target >= total) {
                continue;
            }
            if (ordered.size() <= target) ordered.resize(target + 1);
            ordered[target] = batches[b][j];
        }
    }
    return ordered;
}

}  // namespace gsv::pipeline
