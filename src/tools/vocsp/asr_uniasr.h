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

    static bool prepare(const std::filesystem::path& models, std::stop_token stop);
    std::string transcribe(std::span<const float> audio, std::stop_token stop) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace voc::vocsp
