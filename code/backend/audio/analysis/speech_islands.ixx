export module voc.audio.analysis.speech_islands;
import std;

export extern "C++" {

namespace voc::audio {
struct SpeechIsland {
    double start = 0.0;
    double end = 0.0;
    double duration() const { return end - start; }
};

struct VadOptions {
    float threshold_on = 0.5f;    // 从静音进入语音
    float threshold_off = 0.35f;  // 从语音回到静音（迟滞）
    double min_gap = 0.10;        // 小于此间隔的静音合并
    double min_speech = 0.25;     // 短于此的语音岛丢弃
    double padding = 0.02;        // 岛两端外扩（实测：外扩越小，对齐相似度越高）
};

// 概率序列 → 语音岛（迟滞 + 合并 + 过滤）
std::vector<SpeechIsland> islands_from_probs(const std::vector<float>& probs, const VadOptions& options,
    double window_seconds = 0.032);

// 能量法兜底：用 10ms 帧 RMS 切岛（与 align 之前的行为一致）
std::vector<SpeechIsland> islands_from_energy(const std::vector<float>& frames, const VadOptions& options);

}

}
