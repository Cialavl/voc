module;
#include <torch/types.h>

export module voc.models.roformer.bs_roformer.hyperace;
import std;

export extern "C++" {

namespace rvc::models {

// Segmentation branch of the BS-Roformer HyperACE mask estimator.
torch::Tensor
hyperace_mask(const std::unordered_map<std::string, torch::Tensor> &weights,
              const std::string &prefix, const torch::Tensor &features,
              std::int64_t bins);

} // namespace rvc::models

}
