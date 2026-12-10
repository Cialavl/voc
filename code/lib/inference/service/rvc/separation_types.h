#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace voc {

enum class SeparationFormat { Wav, Flac, Mp3, M4a };
enum class SeparationDevice { Cpu, Cuda, DirectMl };

struct SeparationRequest {
    std::string input, primary, secondary, models, weights, config, preset_id;
    std::vector<std::string> inputs;
    SeparationDevice device = SeparationDevice::Cpu;
    int device_index = 0;
    SeparationFormat format = SeparationFormat::Wav;
    int bitrate = 320;
};

struct SeparationPreset {
    std::string_view id, model_type;
};

struct SeparationProgress {
    std::size_t processed, total;
    std::string message;
    bool error;
    float file_fraction;
};

struct SeparationResult {
    std::size_t total, completed, failed;
    bool cancelled;
};

} // namespace voc
