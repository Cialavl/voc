#pragma once

#include <memory>
#include <span>
#include <stop_token>
#include <string>

namespace voc::vocsp {

struct AsrResult;

std::string ct2_preset_path(const std::string& preset);
bool prepare_ct2_preset(const std::string& preset, const std::string& folder, std::stop_token stop);

class Ct2Asr {
public:
    Ct2Asr(const std::string& folder, const std::string& device, const std::string& precision);
    ~Ct2Asr();
    std::string backend_name() const;
    bool is_multilingual() const;
    AsrResult transcribe(std::span<const float> mono_16k, const std::string& language, std::stop_token stop,
                         bool defer_funasr = false) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace voc::vocsp
