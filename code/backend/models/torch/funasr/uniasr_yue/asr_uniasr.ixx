export module voc.models.funasr.uniasr_yue.asr_uniasr;
import std;

export extern "C++" {

namespace voc::vocsp {

// Native inference for the published Cantonese UniASR checkpoint.
class UniAsr {
public:
    explicit UniAsr(const std::filesystem::path& models, bool cuda = false);
    ~UniAsr();

    std::string transcribe(std::span<const float> audio, std::stop_token stop) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

bool uniasr_supported();

} // namespace voc::vocsp

}
