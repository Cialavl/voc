#pragma once

#include <torch/types.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>

namespace rvc::models {

/// 把 weight_norm 的 (weight_g, weight_v) 折叠成普通 weight（等价于 Python 的
/// torch.nn.utils.remove_weight_norm），原地修改 weights。
///
/// 规则：w = v * (g / ||v||)，范数沿 dim 以外的所有维度（PyTorch 默认 dim=0；
/// hubert 的 pos_conv 是 dim=2）。weight_g 的标准形状与 v 相同、dim 维为 1；
/// 兼容旧格式的 1 维 g。
/// 返回成功折叠的层数；pair 不完整时保留原样并跳过。
std::size_t fold_weight_norm(std::unordered_map<std::string, torch::Tensor>& weights, std::int64_t dim = 0);

/// 只折叠 key 以 prefix 开头的 weight_norm 对（用于同一权重表里不同 dim 的层）。
std::size_t fold_weight_norm_prefix(std::unordered_map<std::string, torch::Tensor>& weights,
                                    std::string_view prefix,
                                    std::int64_t dim);

bool has_weight_norm(const std::unordered_map<std::string, torch::Tensor>& weights);

}  // namespace rvc::models
