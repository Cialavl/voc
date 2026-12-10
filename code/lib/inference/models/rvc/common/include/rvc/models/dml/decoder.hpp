#pragma once

#include <torch/types.h>
#include <functional>
#include <vector>

namespace rvc::models::dml {
// Inputs are the cropped, formant-resampled latent, speaker conditioning and
// harmonic source. The last two tensors may be undefined for models without them.
using Decoder = std::function<torch::Tensor(const torch::Tensor&, const torch::Tensor&,
                                            const torch::Tensor&)>;
class DmlBackend;
using Network = std::function<torch::Tensor(const std::vector<torch::Tensor>&)>;
struct SynthNetworks {
    Network encoder;
    Network flow;
    Decoder decoder;
};
}
