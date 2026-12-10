#pragma once

#include "lib/inference/models/whisper/ctranslate2/decoder.h"

#include <filesystem>

namespace voc::whisper::ct2 {

Decoder open_native(const std::filesystem::path& folder, const std::string& device, const std::string& precision);

} // namespace voc::whisper::ct2
