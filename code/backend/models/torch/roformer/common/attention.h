#pragma once
#include <optional>
#include <torch/types.h>

namespace rvc::models {
enum class CudaAttention { Default, Auto, Cudnn, Flash, Efficient, Math };
torch::Tensor try_cuda_attention(CudaAttention mode, const torch::Tensor& q, const torch::Tensor& k,
                                 const torch::Tensor& v, const std::optional<double>& scale);
}
