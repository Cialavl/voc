#pragma once
// 音色包质量评估：把每个 source.wav 送 ASR 转写，与 source.txt 比对字符相似度。
// 这是"对齐得好不好"的可量化指标，用来对比不同分割算法的效果。
#include "lib/workflows/workshop/voice_export/vocsp.h"

#include <expected>
#include <string>
#include <vector>

namespace voc::vocsp {

struct EvalItem {
    std::string name;
    double seconds = 0.0;   // 音频时长
    double ratio = 0.0;     // 字符相似度 0..1
    std::string expected;   // source.txt
    std::string actual;     // ASR 转写
};

struct EvalSummary {
    int count = 0;
    double mean = 0.0;
    double median = 0.0;
    double p25 = 0.0;
    int low = 0;            // ratio < 0.6 的条数
    double mean_seconds = 0.0;
    int failed = 0;
};

std::expected<EvalSummary, std::string> evaluate_voices(const std::string& voices_dir, const std::string& whisper_model,
    const Events& events, std::vector<EvalItem>* items = nullptr, int limit = 0);

} // namespace voc::vocsp
