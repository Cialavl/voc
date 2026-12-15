#pragma once

#include <torch/types.h>

#include <cstdint>
#include <string>
#include <unordered_map>

namespace rvc::models {

// Segmentation branch of the BS-Roformer HyperACE mask estimator.
// Private implementation header shared by roformer.cpp and hyperace.cpp.
torch::Tensor
hyperace_mask(const std::unordered_map<std::string, torch::Tensor> &weights,
              const std::string &prefix, const torch::Tensor &features,
              std::int64_t bins);

} // namespace rvc::models
