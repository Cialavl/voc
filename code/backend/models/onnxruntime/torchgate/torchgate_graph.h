#pragma once

// Private declaration header for the rvc.core.api implementation units
// (torchgate.cpp, torchgate_graph.cpp).
//
// Include in module purview of rvc.core.api after the global module
// fragment's Torch include plus `import std;`; the core::TorchGate interface
// comes from the module interface and DmlBackend is only used by reference.
// The declarations below attach to rvc.core.api and are not exported.

namespace rvc::models::dml {
class DmlBackend;
using Gate = std::function<torch::Tensor(const torch::Tensor&, const std::optional<torch::Tensor>&)>;
Gate open_gate(DmlBackend& backend, const core::TorchGate::Options& options, std::int64_t hop,
               const torch::Tensor& window, const torch::Tensor& smoothing_filter);
}  // namespace rvc::models::dml
