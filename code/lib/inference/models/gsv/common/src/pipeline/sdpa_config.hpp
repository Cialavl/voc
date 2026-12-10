// ============================================================================
// gsv_cpp —— src/pipeline/sdpa_config.hpp
//
// LibTorch SDPA 后端开关（评估「C++ 用 torch SDPA」与官方 flash-attn 的差异，见 docs/api.md）。
// 官方 GPT-SoVITS 通过第三方 flash_attn 库的 flash_attn_with_kvcache；C++ 不引入该库，
// 只用 LibTorch at::scaled_dot_product_attention。本开关让 C++ 能强制/禁用 flash、
// mem-efficient、math、cudnn 四种后端，用于：
//   1) --sdpa-probe 实测 LibTorch 是否命中 CUDA fused（flash）kernel；
//   2) --infer --sdpa-backend math|flash|... 做数值/性能 A/B。
// 本头文件不 include torch（main.cpp 可用）。
// ============================================================================
#pragma once

#include <string>
#include <string_view>

namespace gsv::pipeline {

// name: auto（LibTorch 默认：flash+mem_efficient+math+cudnn 全开）/ flash / mem-efficient /
//       math / cudnn（只保留该后端；其余组合不支持，保持简单可复现）。失败返回 false + error。
bool set_sdpa_backend(std::string_view name, std::string* error);

// 当前四个后端的 user-enabled 状态，一行文本
std::string sdpa_backend_summary();

}  // namespace gsv::pipeline
