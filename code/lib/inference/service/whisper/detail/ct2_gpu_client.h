#pragma once

#include "lib/inference/models/whisper/ctranslate2/decoder.h"

#include <filesystem>

namespace voc::whisper::client {

bool ct2_module_available();
ct2::Decoder open_ct2(const std::filesystem::path& folder, const std::string& device, const std::string& precision);

} // namespace voc::whisper::client
