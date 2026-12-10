#pragma once

#include "pipeline/v5_pipeline.hpp"

#include <torch/script.h>

#include <functional>
#include <stop_token>

namespace gsv::pipeline {

class T2SCudaGraphCache;

// Reuse the loaded graph's weights, prefill, KV step and sampler. C++ owns the
// decode loop so the acoustic stage can consume a stable prefix before EOS.
void decode_semantic_prefixes(torch::jit::Module& t2s, const torch::Tensor& prompt,
                             T2SCudaGraphCache& graph_cache,
                             const PipelineInputs& inputs, const torch::Device& device,
                             std::int64_t interval, std::stop_token stop,
                             const std::function<void(const torch::Tensor&, bool)>& consume);

// Returns an undefined tensor for archives that only expose a complete forward.
torch::Tensor decode_semantic_eager(torch::jit::Module& t2s, const torch::Tensor& prompt,
                                   T2SCudaGraphCache& graph_cache,
                                   const PipelineInputs& inputs, const torch::Device& device);

}
