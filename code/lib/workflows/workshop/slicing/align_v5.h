#pragma once
// B v5：保留底座（MF 解码 / 能量 / Silero VAD / whisper），只替换"决策层"。
//
//   - 边界候选：语音岛边缘 + 能量/静音/VAD 特征（不再由能量谷直接决定切点）
//   - 全局 DP：match / miss（台词缺失）/ extra（音频多出），不再强迫一一对应
//   - 代价函数：文本 + 时长 + 声学边界 + VAD + 位置连续性（各项归一化后加权）
//   - 置信度：多维向量 + 分档决策（accepted / review / rejected）
//
// 内部时间单位统一为 24kHz 采样（整数），只有展示层才换算成秒。
#include "lib/workflows/workshop/slicing/energy.h"
#include "lib/inference/models/silero_vad/vad.h"

#include <cstdint>
#include <string>
#include <vector>

namespace voc::whisper { struct AsrResult; }

namespace voc::vocsp {

enum class Decision { Accepted, Review, Rejected };

struct SegmentQuality {
    float alignment = 0.0f;   // DP 匹配代价映射
    float text = 0.0f;        // 台词与 ASR 文本相似度
    float duration = 0.0f;    // 时长贴合度
    float boundary = 0.0f;    // 切点声学质量（是否落在自然语音边缘）
    float vad = 0.0f;         // 区间内语音占比
    bool  ctc_available = false;   // 未接入 CTC 时为 false，不伪造分数
    float ctc = 0.0f;
    std::vector<std::string> flags;
    Decision decision = Decision::Review;
};

struct AlignedSegmentV5 {
    int index = 0;
    std::int64_t start = 0;   // 24kHz 采样
    std::int64_t end = 0;
    std::string text;
    int island_first = -1;
    int island_last = -1;
    float cost = 0.0f;
    SegmentQuality quality;
};

struct AlignV5Options {
    int sample_rate = 24000;
    // 代价权重（各项已归一化到 0..1，权重才可比）
    float w_text = 1.0f;
    float w_duration = 1.6f;
    float w_acoustic = 0.8f;
    float w_vad = 0.6f;
    float w_position = 0.4f;
    // 允许"不匹配"的代价
    // 罚分需与"正常匹配代价"同量级：实测良好匹配 cost ≈ 0.7–1.1（权重和 4.4）
    float miss_penalty = 1.30f;    // 某条台词找不到可靠对应
    float extra_penalty = 0.30f;   // 音频里多出、对不上台词的语音岛
    // 分档阈值：anything 低于 reject 直接拒绝；低于 review 进复核档
    float accept_threshold = 0.60f;   // alignment 达到此值且 text 达标才算 accepted
    float review_threshold = 0.40f;   // alignment 低于此值直接 rejected
    float reject_text = 0.45f;        // 文本相似度低于此值直接 rejected
    float review_text = 0.62f;        // 文本相似度低于此值进 review
    int max_islands_per_block = 4;
};

struct AlignV5Result {
    std::vector<AlignedSegmentV5> segments;   // 只含 matched 的段（按台词顺序）
    std::vector<int> unmatched_blocks;        // 没找到对应的台词下标
    int extra_islands = 0;
    float mean_alignment = 0.0f;
};

// vad_probs 可为空（没有 VAD 时退化为能量特征）。
// island_texts：逐语音岛独立转写（与 islands 同长）。给了就用它做文本证据——
// 全档转写按 token 中点切给岛的做法会把邻句的字混进来（实测文本中位数 0.52 vs 逐岛 0.9+）。
AlignV5Result align_blocks_v5(const std::vector<std::string>& blocks, const whisper::AsrResult& asr,
                              const std::vector<SpeechIsland>& islands, const EnergyTrace& trace,
                              const std::vector<float>* vad_probs, const AlignV5Options& options,
                              const std::vector<std::string>* island_texts = nullptr);

// CTC 精修后重算质量向量与决策：精修改变了 start/end，
// duration_fit / boundary / vad / alignment 都必须按新边界重算，否则决策还是旧信息。
void rescore_alignment(AlignV5Result& result, const std::vector<std::string>& blocks,
                       const std::vector<SpeechIsland>& islands, const EnergyTrace& trace,
                       const std::vector<float>* vad_probs, const AlignV5Options& options);

// 诊断输出：每段的边界、代价、各维置信度与决策（可直接落盘做回归对比）
std::string describe_alignment(const AlignV5Result& result);

} // namespace voc::vocsp
