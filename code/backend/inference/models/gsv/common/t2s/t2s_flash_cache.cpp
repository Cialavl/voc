module;
#include <ATen/core/Tensor.h>

#include <cmath>
#ifdef GSV_WITH_FLASH_KVCACHE
#include <ATen/cuda/CUDAContext.h>

// LibTorch's static FlashAttention backend contains the cache operation from
// flash_api.cpp, alongside the prefill operations declared in flash_api.h.
namespace pytorch_flash {
std::tuple<at::Tensor, at::Tensor> mha_fwd_kvcache(at::Tensor&, const at::Tensor&, const at::Tensor&,
    std::optional<const at::Tensor>&, std::optional<const at::Tensor>&, std::optional<const at::Tensor>&,
    std::optional<const at::Tensor>&, std::optional<const at::Tensor>&, std::optional<const at::Tensor>&,
    std::optional<at::Tensor>&, std::optional<at::Tensor>&, std::optional<at::Tensor>&,
    float, bool, int, int, float, bool, int);
}
#endif

module gsv.t2s;
import std;
import gsv.t2s.plan;

extern "C++" {
namespace gsv::pipeline {
bool flash_cache_available(const at::Tensor& example) {
#ifdef GSV_WITH_FLASH_KVCACHE
    return example.is_cuda() && (example.scalar_type() == at::kHalf || example.scalar_type() == at::kBFloat16) &&
           at::cuda::getDeviceProperties(example.get_device())->major >= 8;
#else
    (void)example;
    return false;
#endif
}

at::Tensor flash_cache_step(at::Tensor query, const at::Tensor& keys, const at::Tensor& values,
                            const at::Tensor& new_key, const at::Tensor& new_value, const at::Tensor& lengths) {
#ifdef GSV_WITH_FLASH_KVCACHE
    std::optional<const at::Tensor> k(new_key), v(new_value), used(lengths), no_input;
    std::optional<at::Tensor> no_output;
    return std::get<0>(pytorch_flash::mha_fwd_kvcache(query, keys, values, k, v, used, no_input, no_input,
        no_input, no_output, no_output, no_output, 1.f / std::sqrt(static_cast<float>(query.size(-1))),
        false, -1, -1, 0.f, true, 0));
#else
    throw std::logic_error("FlashAttention KV cache is unavailable in this LibTorch build");
#endif
}
}
} // extern "C++"
