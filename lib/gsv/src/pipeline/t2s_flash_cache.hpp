#pragma once

#include <ATen/core/Tensor.h>

namespace gsv::pipeline {
bool flash_cache_available(const at::Tensor& example);
at::Tensor flash_projection(const at::Tensor& x, const at::Tensor& weight, const at::Tensor& bias);

// Layout of query, updates and caches is [batch, sequence, heads, head dimension].
// Each entry in lengths is the number of valid cached positions before this step.
at::Tensor flash_cache_step(at::Tensor query, const at::Tensor& keys, const at::Tensor& values,
                            const at::Tensor& new_key, const at::Tensor& new_value, const at::Tensor& lengths);
}
