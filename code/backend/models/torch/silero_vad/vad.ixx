export module voc.models.silero_vad.vad;
import std;

export extern "C++" {

// 语音活动检测（Silero VAD，TorchScript）：比能量阈值稳得多，能区分音乐/呼吸/噪声。
// 模型缺失时调用方退回能量法（见 energy.h）。

namespace voc::vocsp {

class SileroVad {
public:
    explicit SileroVad(const std::string& model_path, bool cuda = false);
    ~SileroVad();
    SileroVad(const SileroVad&) = delete;
    SileroVad& operator=(const SileroVad&) = delete;

    bool probabilities(const std::vector<float>& mono_16k, std::vector<float>& probs,
                       std::stop_token stop = {});

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace voc::vocsp

}
