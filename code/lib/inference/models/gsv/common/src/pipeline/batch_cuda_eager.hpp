#pragma once
#include "model/native_cuda_pipe.hpp"
#include "pipeline/batch_t2s.hpp"

namespace gsv::pipeline {
class BatchCudaEager {
  public:
    static bool available();
    BatchCudaEager(const BatchT2SOptions &options, const std::filesystem::path &path);
    BatchT2SResult run(const BatchT2SRequest &request, const torch::Tensor &phones, const torch::Tensor &lengths,
                       const torch::Tensor &bert, const torch::Tensor &prompt);

  private:
    model::NativeCudaPipe pipe_;
    torch::Device device_;
};
} // namespace gsv::pipeline
