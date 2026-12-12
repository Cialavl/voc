module;
#include <torch/types.h>

export module voc.models.vr_separator.vr_separator;
import std;
export import rvc.models.roformer;
export import rvc.models.vr_network;
export import voc.models.vr_separator.vr_presets;

export extern "C++" {

namespace rvc::models {
class VrSeparator final : private VrNetwork {
public:
    VrSeparator(const std::filesystem::path& path, torch::Device device,
                const RoformerOptions& options, const vr::Preset& preset);
    const std::vector<std::string> stems;
    std::vector<RoformerStem> separate(const Tensor& input, std::stop_token stop,
                                       const std::function<void(float)>& progress) const;
private:
    const vr::Parameters& params_;
    torch::Device device_;
    RoformerOptions options_;
    bool recurrent_;
    Tensor predict(const Tensor& magnitude, int shift, std::stop_token stop) const;
    Tensor reconstruct(const Tensor& combined, const Tensor& high_end) const;
};
}

}
