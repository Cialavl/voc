#pragma once

#include "lib/inference/models/whisper/common/types.h"
#include "lib/inference/models/whisper/ctranslate2/decoder.h"

#include <filesystem>
#include <memory>

namespace voc::whisper::ct2 {

void validate_model_directory(const std::filesystem::path& folder);

struct WhisperModel {
    explicit WhisperModel(Decoder decoder);
    ~WhisperModel();

    bool is_multilingual() const;
    bool using_cuda() const;
    std::string backend_name() const;
    AsrResult transcribe(std::span<const float> mono_16k, const std::string& language,
                         const WhisperDecodeOptions& options) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace voc::whisper::ct2
