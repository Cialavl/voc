#pragma once
#include "rvc/models/roformer.hpp"
#include "rvc/models/vr_network.hpp"
#include "lib/inference/models/vr_separator/vr_presets.hpp"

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
