module;
#include <torch/types.h>

export module rvc.models.dml.torchgate_graph;
import std;
export import rvc.core.api;
export import rvc.models.dml;

export extern "C++" {

namespace rvc::models::dml {
using Gate = std::function<torch::Tensor(const torch::Tensor&, const std::optional<torch::Tensor>&)>;
Gate open_gate(DmlBackend& backend, const core::TorchGate::Options& options, std::int64_t hop,
               const torch::Tensor& window, const torch::Tensor& smoothing_filter);
}

}
