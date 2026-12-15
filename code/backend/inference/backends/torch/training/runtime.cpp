module;
#include <ATen/CPUGeneratorImpl.h>
#include <ATen/ops/randperm.h>
#include <torch/cuda.h>
#include <torch/types.h>

#include "parallel.h"

module voc.compute.runtime;
import std;

namespace voc::compute {
bool cuda_available() { return torch::cuda::is_available(); }
std::size_t cuda_device_count() { return torch::cuda::device_count(); }
void validate_devices(std::string_view spec) { voc::torch_backend::parse_training_devices(spec); }

struct Permutations::State {
    at::Generator generator;
};

Permutations::Permutations(std::uint64_t seed)
    : state_(std::make_unique<State>(at::detail::createCPUGenerator(seed))) {}
Permutations::~Permutations() = default;

std::vector<std::size_t> Permutations::next(std::size_t count) {
    if (!count) return {};
    const auto order = at::randperm(static_cast<std::int64_t>(count), state_->generator, at::kLong);
    const auto* data = order.data_ptr<std::int64_t>();
    return std::vector<std::size_t>(data, data + count);
}
}
