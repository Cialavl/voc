#include "attention.h"
#ifdef RVC_WITH_CUDA
#include <ATen/native/transformers/cuda/sdp_utils.h>
#include <ATen/ops/_scaled_dot_product_cudnn_attention.h>
#include <ATen/ops/_scaled_dot_product_attention_math.h>
#include <ATen/ops/_scaled_dot_product_flash_attention.h>
#include <ATen/ops/_scaled_dot_product_efficient_attention.h>
#endif

namespace rvc::models {
using torch::Tensor;
Tensor try_cuda_attention(CudaAttention mode, const Tensor& q, const Tensor& k, const Tensor& v,
                          const std::optional<double>& scale) {
#ifdef RVC_WITH_CUDA
    const sdp::sdp_params params{q,k,v,{},0.,false,false};
    try {
        switch (mode) {
        case CudaAttention::Cudnn:
            if (sdp::can_use_cudnn_attention(params,false))
                return std::get<0>(at::_scaled_dot_product_cudnn_attention(q,k,v,{},false,0.,false,false,scale));
            break;
        case CudaAttention::Flash:
            if (q.size(-1) % 8 == 0 && sdp::can_use_flash_attention(params,false))
                return std::get<0>(at::_scaled_dot_product_flash_attention(q,k,v,0.,false,false,scale));
            break;
        case CudaAttention::Efficient:
            if (sdp::can_use_mem_efficient_attention(params,false))
                return std::get<0>(at::_scaled_dot_product_efficient_attention(q,k,v,{},false,0.,false,scale));
            break;
        case CudaAttention::Math:
            return std::get<0>(at::_scaled_dot_product_attention_math(q,k,v,{},0.,false,{},scale));
        default: break;
        }
    } catch (const c10::OutOfMemoryError&) { throw; }
      catch (const c10::Error&) { /* Retry with the source's next available SDPA backend. */ }
#endif
    return {};
}
} // namespace rvc::models
