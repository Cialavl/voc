#pragma once
#include "pipeline/batch_t2s.hpp"
#include "pipeline/t2s_cuda_graph.hpp"

namespace gsv::pipeline {
BatchT2SResult decode_pruned(torch::jit::Module& module, const BatchT2SRequest& request,
    T2SCudaGraphCache& cache, const torch::Tensor& phones, const std::vector<std::int64_t>& lengths,
    const torch::Tensor& bert, const torch::Tensor& prompt);
}
