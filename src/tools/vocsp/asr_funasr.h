#pragma once

#include <stop_token>
#include <string>
#include <vector>

namespace voc::vocsp {

bool funasr_assets_available(const std::string& models, const std::string& variant);
bool prepare_funasr_assets(const std::string& models, const std::string& variant, std::stop_token stop,
                           bool verify_cached = false);
std::string transcribe_funasr(const std::string& models, const std::string& variant,
                            const std::vector<float>& mono_16k, std::stop_token stop);

} // namespace voc::vocsp
