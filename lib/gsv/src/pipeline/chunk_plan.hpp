// ============================================================================
// gsv_cpp —— src/pipeline/chunk_plan.hpp
//
// v5 CFM 分块策略（纯整数运算，不依赖 torch，便于单测/核对）。
// 严格对应 GPT_SoVITS/module/models_v5.py::synthesize_v5_mel：
//
//   reference_frames = min(reference_mel.T, reference_features.T)
//   reference_mel    = reference_mel[..., :reference_frames][..., -500:]
//   reference_features = reference_features[..., :reference_frames][..., -500:]
//   reference_frames = reference_mel.shape[-1]         # 实际保留的参考帧数
//   chunk_frames = min(1000 - reference_frames, 640)
//   for index, start in enumerate(range(0, target.T, chunk_frames)):
//       target = target_features[..., start:start+chunk_frames]
//       if index == 0: prompt, features = original_mel, original_features
//       else:
//           tail   = min(32, reference_frames, rolling_mel.shape[-1], rolling_features.shape[-1])
//           prefix = reference_frames - tail
//           prompt   = cat(original_mel[..., :prefix],       rolling_mel[..., -tail:])
//           features = cat(original_features[..., :prefix],  rolling_features[..., -tail:])
//       mu = cat(features, target).transpose(2,1)          # [1, T, 512]
//       generated = cfm(mu, ...)[..., prompt.shape[-1]:]
//       rolling_mel      = generated[..., -reference_frames:]
//       rolling_features = target[..., -reference_frames:]
// ============================================================================
#pragma once

#include <cstdint>
#include <vector>

namespace gsv::pipeline {

struct V5ChunkConfig {
    std::int64_t reference_frames = 500;          // V5_REFERENCE_FRAMES
    std::int64_t total_chunk_frames = 1000;       // V5_TOTAL_CHUNK_FRAMES
    std::int64_t max_target_chunk_frames = 640;   // V5_MAX_TARGET_CHUNK_FRAMES
    std::int64_t rolling_tail_frames = 32;        // V5_ROLLING_TAIL_FRAMES
};

struct ChunkSpec {
    std::int64_t index = 0;
    std::int64_t target_start = 0;              // fea_todo 上的 [start, end)
    std::int64_t target_end = 0;
    std::int64_t prompt_prefix_frames = 0;      // index>0: original 部分帧数（= reference_frames - tail）
    std::int64_t prompt_tail_frames = 0;        // index>0: rolling 尾部帧数（块间衔接）
    std::int64_t prompt_frames = 0;             // prompt/features 总长（= reference_frames）
    std::int64_t mu_frames = 0;                 // prompt_frames + target 帧数

    [[nodiscard]] std::int64_t target_frames() const { return target_end - target_start; }
};

struct ChunkPlan {
    std::int64_t mel_frames = 0;              // mel2 帧数
    std::int64_t fea_ref_frames = 0;          // fea_ref 帧数
    std::int64_t target_frames = 0;           // fea_todo 帧数
    std::int64_t min_reference_frames = 0;    // min(mel2.T, fea_ref.T)
    std::int64_t reference_frames = 0;        // min(min_reference_frames, 500)：ref_mel/ref_fea 实际长度
    std::int64_t chunk_frames = 0;            // 每块目标帧数
    std::vector<ChunkSpec> chunks;
};

// 规划分块。约束与 Python 一致：参考帧超过总块长时 chunk_frames<=0（Python 侧会死循环），
// 这里直接抛 std::invalid_argument。
ChunkPlan plan_v5_chunks(std::int64_t mel_frames, std::int64_t fea_ref_frames, std::int64_t target_frames,
                         const V5ChunkConfig& config = {});

}  // namespace gsv::pipeline
