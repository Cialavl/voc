module;
#include <torch/types.h>

export module rvc.models.separation_model;
import std;
export import rvc.models.roformer;

export extern "C++" {

namespace rvc::models {

bool supports_separation_architecture(std::string_view architecture, std::string_view model_name);

class VrSeparator;
class SeparationModel {
public:
    SeparationModel(const std::filesystem::path& weights, const std::filesystem::path& config,
                    torch::Device device, const RoformerOptions& options);
    ~SeparationModel();
    int sample_rate() const;
    const std::vector<std::string>& instruments() const;
    std::vector<RoformerStem> separate(const torch::Tensor& stereo, std::stop_token stop = {},
        const std::function<void(float)>& progress = {}) const;
private:
    struct LegacySeparator;
    struct LegacyBag;
    std::unique_ptr<VrSeparator> vr_;
    std::unique_ptr<LegacyBag> bag_;
    std::unique_ptr<LegacySeparator> legacy_;
    std::unique_ptr<Roformer> roformer_;
    int legacy_stem_batch_size_{};
};

} // namespace rvc::models

}
