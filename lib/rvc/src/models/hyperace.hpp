#pragma once

#include <string>
#include <torch/types.h>
#include <unordered_map>

namespace rvc::models {

// Segmentation branch of the BS-Roformer HyperACE mask estimator.
torch::Tensor
hyperace_mask(const std::unordered_map<std::string, torch::Tensor> &weights,
              const std::string &prefix, const torch::Tensor &features,
              int64_t bins);

} // namespace rvc::models
