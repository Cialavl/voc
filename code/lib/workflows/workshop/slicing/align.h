#pragma once
// 全局单调对齐：把已知台词块与 ASR 的 token 时间轴做一次整体对齐（Needleman-Wunsch），
// 而不是逐块贪心。输出每段的 (start, end) 与置信度（该段字符被成功对上的比例）。
//
//   台词全文（115 段，块边界已知）  ──┐
//                                     ├─ 全局 DP（匹配 +2 / 不匹配 -1 / 空位 -1）
//   ASR 字符流（每个字符带 t0,t1）   ──┘
//                                     ↓
//              块边界落在 ASR 时间轴上的位置 → 秒
#include "lib/inference/models/silero_vad/vad.h"

#include <string>
#include <vector>

namespace voc::whisper { struct AsrResult; }

namespace voc::vocsp {

struct AlignedSegment {
    int index = 0;
    double start = 0.0;
    double end = 0.0;
    double confidence = 0.0;   // 0..1：该段字符被对上 ASR 的比例
    std::string text;
};

struct AlignOptions {
    double min_confidence = 0.30;   // 低于此值的段判为"台词与音频不符"
};

// islands 由调用方提供（Silero VAD 或能量法），切点因此总是落在停顿处
std::vector<AlignedSegment> align_blocks(const std::vector<std::string>& blocks, const whisper::AsrResult& asr,
                                         const std::vector<SpeechIsland>& islands, const AlignOptions& options);

} // namespace voc::vocsp
