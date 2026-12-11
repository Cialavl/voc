module;

module voc.inference.service.enhancement.enhancement;
import std;

extern "C++" {
namespace voc::inference {

AudioBatchResult denoise(const DenoiseOptions& request, std::stop_token stop,
                         const std::function<void(const gsv::train::AudioBatchProgress&)>& progress) {
    return gsv::train::run_denoise(request, stop, progress);
}

AudioBatchResult separate(const UvrOptions& request, std::stop_token stop,
                          const std::function<void(const gsv::train::AudioBatchProgress&)>& progress) {
    return gsv::train::run_uvr(request, stop, progress);
}

} // namespace voc::inference
} // extern "C++"
