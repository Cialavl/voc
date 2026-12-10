module;
#include "lib/inference/service/rvc/separation_types.h"

export module voc.inference.separation;
import std;

export namespace voc::inference {

using voc::SeparationProgress;
using voc::SeparationRequest;
using voc::SeparationResult;
using voc::SeparationPreset;

std::span<const SeparationPreset> separation_model_presets();
SeparationResult separate(const SeparationRequest& request, std::stop_token stop,
    const std::function<void(SeparationProgress)>& progress);

} // namespace voc::inference
