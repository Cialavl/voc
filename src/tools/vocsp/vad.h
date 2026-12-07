#pragma once
// 语音活动检测（Silero VAD，TorchScript）：比能量阈值稳得多，能区分音乐/呼吸/噪声。
// 模型缺失时调用方退回能量法（见 energy.h）。
#include <memory>
#include <stop_token>
#include <string>
#include <vector>

namespace voc::vocsp {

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

class SileroVad {
public:
    explicit SileroVad(const std::string& model_path);
    ~SileroVad();
    SileroVad(const SileroVad&) = delete;
    SileroVad& operator=(const SileroVad&) = delete;

    bool probabilities(const std::vector<float>& mono_16k, std::vector<float>& probs,
                       std::stop_token stop = {});

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// 以 512 采样（32ms @16k）为窗，逐窗给出语音概率
bool silero_speech_probs(const std::string& model_path, const std::vector<float>& mono_16k,
                         std::vector<float>& probs, std::string& error);

// 概率序列 → 语音岛（迟滞 + 合并 + 过滤）
std::vector<SpeechIsland> islands_from_probs(const std::vector<float>& probs, const VadOptions& options);

// 能量法兜底：用 10ms 帧 RMS 切岛（与 align 之前的行为一致）
std::vector<SpeechIsland> islands_from_energy(const std::vector<float>& frames, const VadOptions& options);

} // namespace voc::vocsp
