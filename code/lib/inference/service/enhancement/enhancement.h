#pragma once

#include <gsv/data_tools.h>

namespace voc::inference {

// Preserve the engine's per-file progress and cancellation contract.
using gsv::train::AudioBatchResult;
using gsv::train::DenoiseOptions;
using gsv::train::UvrOptions;

AudioBatchResult denoise(const DenoiseOptions& request, std::stop_token stop,
                         const std::function<void(const gsv::train::AudioBatchProgress&)>& progress);
AudioBatchResult separate(const UvrOptions& request, std::stop_token stop,
                          const std::function<void(const gsv::train::AudioBatchProgress&)>& progress);

} // namespace voc::inference
