#pragma once

#include <filesystem>
#include <stop_token>
#include <string>

namespace voc::vocsp {

bool prepare_funasr_assets(const std::string& models, const std::string& variant, std::stop_token stop,
    bool verify_cached = false);
bool prepare_punctuation_assets(const std::filesystem::path& directory, std::stop_token stop);
bool prepare_uniasr_assets(const std::filesystem::path& models, std::stop_token stop);

} // namespace voc::vocsp
