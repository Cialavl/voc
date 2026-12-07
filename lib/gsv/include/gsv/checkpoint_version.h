#pragma once
#include <filesystem>
#include <string_view>

namespace gsv::model {
// Returns an empty view if the header does not identify either supported V5 variant.
std::string_view identify_v5_checkpoint(const std::filesystem::path& path);
}
