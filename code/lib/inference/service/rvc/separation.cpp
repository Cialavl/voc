module;
#include "lib/inference/service/rvc/separation_types.h"
#include "lib/foundation/paths/fsutil.h"
#include "rvc/pipeline/separation.hpp"

module voc.inference.separation;
import std;

namespace voc::inference {

std::span<const SeparationPreset> separation_model_presets() {
    static const auto presets = [] {
        std::vector<SeparationPreset> result;
        for (const auto& preset : rvc::pipeline::separation_presets())
            result.push_back({preset.id, preset.model_type});
        return result;
    }();
    return presets;
}

SeparationResult separate(const SeparationRequest& request, std::stop_token stop,
    const std::function<void(SeparationProgress)>& progress) {
    rvc::pipeline::SeparationRequest native;
    native.input = to_path(request.input);
    native.primary = to_path(request.primary);
    native.secondary = to_path(request.secondary.empty() ? request.primary : request.secondary);
    native.models = to_path(request.models);
    native.weights = to_path(request.weights);
    native.config = to_path(request.config);
    native.preset_id = request.preset_id;
    for (const auto& path : request.inputs) native.inputs.push_back(to_path(path));
    switch (request.device) {
    case SeparationDevice::Cpu: native.device = "cpu"; break;
    case SeparationDevice::Cuda: native.device = "cuda"; break;
    case SeparationDevice::DirectMl: native.device = "dml:" + std::to_string(request.device_index); break;
    }
    switch (request.format) {
    case SeparationFormat::Wav: native.format = rvc::io::AudioFormat::Wav; break;
    case SeparationFormat::Flac: native.format = rvc::io::AudioFormat::Flac; break;
    case SeparationFormat::Mp3: native.format = rvc::io::AudioFormat::Mp3; break;
    case SeparationFormat::M4a: native.format = rvc::io::AudioFormat::M4a; break;
    }
    native.bitrate = request.bitrate;
    const auto result = rvc::pipeline::separate_audio(native, stop, [&](rvc::pipeline::SeparationProgress event) {
        if (progress) progress({event.processed, event.total, std::move(event.message), event.error, event.file_fraction});
    });
    return {result.total, result.completed, result.failed, result.cancelled};
}

} // namespace voc::inference
