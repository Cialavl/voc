#pragma once

#include "rvc/core/torchgate.hpp"
#include "rvc/models/dml/decoder.hpp"

namespace rvc::models::dml {
using Gate = std::function<torch::Tensor(const torch::Tensor&, const std::optional<torch::Tensor>&)>;
Gate open_gate(DmlBackend& backend, const core::TorchGate::Options& options, int64_t hop,
               const torch::Tensor& window, const torch::Tensor& smoothing_filter);
}
