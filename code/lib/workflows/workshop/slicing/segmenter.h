#pragma once
// 顺序反馈分割：连续边界 + 能量谷候选 + 逐块打分（有 ASR 时用转写相似度，没有时用
// 「时长贴合度 + 静音程度」启发式）。算法结构与原 Python 脚本一致。
#include "lib/workflows/workshop/slicing/energy.h"
#include "lib/inference/models/silero_vad/vad.h"

#include <string>
#include <vector>

namespace voc::vocsp {

struct Segment {
    int index = 0;
    double start = 0.0;
    double end = 0.0;
    std::string text;
    double score = 0.0;   // 边界置信度 0..1
};

// 可选 ASR 校验后端（保持接口，便于以后接 Whisper）
struct AsrVerifier {
    virtual ~AsrVerifier() = default;
    // [start, end) 段落的转写结果与 expected_text 的相似度 0..1
    virtual double similarity(double start, double end, const std::string& expected_text) = 0;
};

struct SegmentOptions {
    int sample_rate = 24000;
    AsrVerifier* verifier = nullptr;
};

std::vector<Segment> segment_blocks(const std::vector<float>& mono, const std::vector<std::string>& blocks,
                                    const EnergyTrace& trace, const SegmentOptions& options);

// 没有 ASR 时的兜底：按"有效字数占比"把台词段分配到语音岛序列上，边界落在岛边缘
std::vector<Segment> segments_from_islands(const std::vector<std::string>& blocks,
                                           const std::vector<SpeechIsland>& islands);

} // namespace voc::vocsp
