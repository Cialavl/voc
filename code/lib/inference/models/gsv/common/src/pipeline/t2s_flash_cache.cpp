#include "pipeline/t2s_flash_cache.hpp"

#include <cmath>
#include <stdexcept>
#include <algorithm>
#include <array>
#include <ATen/ops/linear.h>
#include <ATen/ops/empty.h>

#ifdef GSV_WITH_FLASH_KVCACHE
#include <ATen/cuda/CUDAContext.h>
#include <optional>
#include <tuple>
#if defined(_WIN32)
#include "model/native_cuda_pipe.hpp"
#include "pipeline/flash_kernel_abi.hpp"
#include <windows.h>
#endif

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

namespace gsv::pipeline {
#if defined(GSV_WITH_FLASH_KVCACHE) && defined(_WIN32)
namespace {
HMODULE matched_runtime() {
    static auto module = [] {
        const auto file = model::NativeCudaPipe::executable(L"gsv_ar_projection.dll");
        return LoadLibraryExW(file.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    }();
    return module;
}
// FlashAttention 2.8.3 chooses the smallest division attaining 85% of
// the best estimated SM occupancy. One V5 query occupies one 64-row block.
int cache_splits(int batch_heads, int capacity, int sm_count) {
    const int slots=2*sm_count, blocks=(capacity+255)/256;
    if (batch_heads >= .8f*slots || blocks <= 1) return 1;
    const int limit=std::min({128,slots,blocks});
    std::array<float,129> efficiency{};
    float best=0.f;
    const auto blocks_per_split=[blocks](int n){ return (blocks+n-1)/n; };
    for(int n=1;n<=limit;++n) {
        if (n>1 && blocks_per_split(n)==blocks_per_split(n-1)) continue;
        const float waves=static_cast<float>(batch_heads*n)/slots;
        efficiency[n]=waves/std::ceil(waves);
        best=std::max(best,efficiency[n]);
    }
    for(int n=1;n<=limit;++n) if(efficiency[n]>=.85*best) return n;
    return 1;
}
}
#endif
at::Tensor flash_projection(const at::Tensor& x, const at::Tensor& weight, const at::Tensor& bias) {
#if defined(GSV_WITH_FLASH_KVCACHE) && defined(_WIN32)
    using Projection = const char* (*)(int, void*, void*, void*, void*, void*, int64_t, int64_t, int64_t);
    static const auto project = []() -> Projection {
        auto module = matched_runtime();
        return module ? reinterpret_cast<Projection>(GetProcAddress(module, "gsv_ar_projection_v1")) : nullptr;
    }();
    if (project && x.is_cuda() && x.scalar_type() == at::kHalf && x.is_contiguous() &&
        weight.is_contiguous() && (!bias.defined() || bias.is_contiguous())) {
        auto shape = x.sizes().vec();
        shape.back() = weight.size(0);
        auto result = at::empty(shape, x.options());
        const auto device = x.get_device();
        const char* error = project(device, c10::cuda::getCurrentCUDAStream(device).stream(),
            x.data_ptr(), weight.data_ptr(), bias.defined() ? bias.data_ptr() : nullptr, result.data_ptr(), x.numel() / x.size(-1),
            x.size(-1), weight.size(0));
        if (error) throw std::runtime_error(error);
        return result;
    }
#endif
    return at::linear(x,weight,bias);
}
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
#ifdef _WIN32
    static const auto kernel=matched_runtime() ? reinterpret_cast<FlashKernel>(
        GetProcAddress(matched_runtime(), "gsv_flash_cache_v1")) : nullptr;
    const int batch=static_cast<int>(query.size(0)), heads=static_cast<int>(query.size(2));
    const auto major=at::cuda::getDeviceProperties(query.get_device())->major;
    if(kernel && (major==8 || major==9 || major==10 || major==12) &&
       query.scalar_type()==at::kHalf && query.size(1)==1 && query.size(3)==32 &&
       keys.is_contiguous() && values.is_contiguous() && lengths.is_contiguous() &&
       query.stride(3)==1 && query.stride(2)==32 && new_key.strides()==query.strides() &&
       new_value.strides()==query.strides()) {
        const int device=query.get_device(), capacity=static_cast<int>(keys.size(1));
        const int splits=cache_splits(batch*heads,capacity,at::cuda::getDeviceProperties(device)->multiProcessorCount);
        auto output=at::empty(query.sizes(),query.options());
        const auto floats=query.options().dtype(at::kFloat);
        auto lse=at::empty({batch,heads,1},floats);
        auto partial_lse=splits>1 ? at::empty({splits,batch,heads,1},floats) : at::Tensor{};
        auto partial_output=splits>1 ? at::empty({splits,batch,heads,1,32},floats) : at::Tensor{};
        FlashCacheBuffers args{query.data_ptr(),new_key.data_ptr(),new_value.data_ptr(),
            keys.data_ptr(),values.data_ptr(),output.data_ptr(),lengths.data_ptr<int>(),lse.data_ptr(),
            splits>1 ? partial_lse.data_ptr() : nullptr,splits>1 ? partial_output.data_ptr() : nullptr,
            query.stride(0),batch,capacity,heads,splits};
        if(const auto* error=kernel(&args,c10::cuda::getCurrentCUDAStream(device).stream()))
            throw std::runtime_error(error);
        return output;
    }
#endif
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
