#pragma once
#include "model/native_cuda_pipe.hpp"
#include <torch/script.h>

namespace gsv::model {
enum class AcousticStage : int64_t { reference = 1, condition, flow, vocoder };
class AcousticCuda {
  public:
    static bool available(const std::filesystem::path &dir);
    AcousticCuda(const std::filesystem::path &dir, int index);
    std::vector<at::Tensor> run(AcousticStage stage, std::vector<at::Tensor> inputs, double speed = 1.);

  private:
    NativeCudaPipe pipe_;
};
} // namespace gsv::model
