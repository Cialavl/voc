// ============================================================================
// gsv_cpp —— src/pipeline/chunk_plan.cpp
// ============================================================================
#include "pipeline/chunk_plan.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace gsv::pipeline {

ChunkPlan plan_v5_chunks(std::int64_t mel_frames, std::int64_t fea_ref_frames, std::int64_t target_frames,
                         const V5ChunkConfig& config) {
    if (mel_frames <= 0 || fea_ref_frames <= 0) {
        throw std::invalid_argument("plan_v5_chunks: mel2 / fea_ref 帧数必须为正");
    }
    if (config.reference_frames <= 0 || config.total_chunk_frames <= 0 || config.max_target_chunk_frames <= 0) {
        throw std::invalid_argument("plan_v5_chunks: 分块常量必须为正");
    }

    ChunkPlan plan;
    plan.mel_frames = mel_frames;
    plan.fea_ref_frames = fea_ref_frames;
    plan.target_frames = target_frames;
    plan.min_reference_frames = std::min(mel_frames, fea_ref_frames);
    plan.reference_frames = std::min(plan.min_reference_frames, config.reference_frames);
    plan.chunk_frames = std::min(config.total_chunk_frames - plan.reference_frames, config.max_target_chunk_frames);
    if (plan.chunk_frames <= 0) {
        throw std::invalid_argument("plan_v5_chunks: 参考帧 " + std::to_string(plan.reference_frames) +
                                    " 占满总块长 " + std::to_string(config.total_chunk_frames) +
                                    "，无法继续分块（与 Python 实现行为一致，属于非法输入）");
    }

    std::int64_t previous_target_frames = 0;
    std::int64_t index = 0;
    for (std::int64_t start = 0; start < target_frames; start += plan.chunk_frames, ++index) {
        ChunkSpec spec;
        spec.index = index;
        spec.target_start = start;
        spec.target_end = std::min(start + plan.chunk_frames, target_frames);
        if (index == 0) {
            spec.prompt_prefix_frames = 0;
            spec.prompt_tail_frames = 0;
            spec.prompt_frames = plan.reference_frames;  // prompt = original_mel / original_features
        } else {
            // 上一块 generated 长度 = 上一块 target 长度；rolling 截到 reference_frames 帧。
            // Python: tail = min(32, reference_frames, rolling_mel.T, rolling_features.T)
            const std::int64_t previous_rolling_frames = std::min(plan.reference_frames, previous_target_frames);
            const std::int64_t tail =
                std::min({config.rolling_tail_frames, plan.reference_frames, previous_rolling_frames});
            spec.prompt_tail_frames = tail;
            spec.prompt_prefix_frames = plan.reference_frames - tail;
            spec.prompt_frames = plan.reference_frames;
        }
        spec.mu_frames = spec.prompt_frames + spec.target_frames();
        plan.chunks.push_back(spec);
        previous_target_frames = spec.target_frames();
    }
    return plan;
}

}  // namespace gsv::pipeline
