export module voc.inference.service.enhancement.denoise;
import std;
export import voc.models.audio_batch;

export extern "C++" {
namespace voc::inference {

using gsv::train::AudioBatchResult;
using gsv::train::DenoiseOptions;

AudioBatchResult denoise(const DenoiseOptions& request, std::stop_token stop,
                         const std::function<void(const gsv::train::AudioBatchProgress&)>& progress);

} // namespace voc::inference
}
