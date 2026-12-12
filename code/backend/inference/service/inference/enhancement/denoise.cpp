module voc.inference.service.enhancement.denoise;
import std;

extern "C++" {
namespace voc::inference {

AudioBatchResult denoise(const DenoiseOptions& request, std::stop_token stop,
                         const std::function<void(const gsv::train::AudioBatchProgress&)>& progress) {
    return gsv::train::run_denoise(request, stop, progress);
}

} // namespace voc::inference
}
