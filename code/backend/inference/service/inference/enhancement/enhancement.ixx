export module voc.inference.service.enhancement.enhancement;
import std;
export import voc.inference.service.enhancement.denoise;

export extern "C++" {

namespace voc::inference {

// Preserve the engine's per-file progress and cancellation contract.
using gsv::train::UvrOptions;
AudioBatchResult separate(const UvrOptions& request, std::stop_token stop,
                          const std::function<void(const gsv::train::AudioBatchProgress&)>& progress);

} // namespace voc::inference

}
