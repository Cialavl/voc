#pragma once

#include <filesystem>
#include <stop_token>
#include <cstdint>
#include <string_view>

namespace voc::vocsp {
// GSV_MODEL_HUB may point to an HF-compatible mirror with the same immutable revisions.
bool fetch_g2pw_onnx(const std::filesystem::path& file, std::string_view hub = {});
bool prepare_g2pw_frontend(const std::filesystem::path& frontend, std::stop_token stop);
void install_gsv_models(const std::filesystem::path& workspace, std::string_view group, std::string_view hub);
bool fetch_hub_weight(const std::filesystem::path& file, std::string_view hub, std::string_view relative_url,
                      std::uint64_t size, std::string_view sha256);
}
