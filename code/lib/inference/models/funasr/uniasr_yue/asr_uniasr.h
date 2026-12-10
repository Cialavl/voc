#pragma once

#include <filesystem>
#include <memory>
#include <span>
#include <stop_token>
#include <string>

namespace voc::vocsp {

// Native inference for the published Cantonese UniASR checkpoint.
class UniAsr {
public:
    explicit UniAsr(const std::filesystem::path& models);
    ~UniAsr();

    std::string transcribe(std::span<const float> audio, std::stop_token stop) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

bool uniasr_supported();

} // namespace voc::vocsp
