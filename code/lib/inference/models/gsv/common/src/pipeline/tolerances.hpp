// ============================================================================
// gsv_cpp —— src/pipeline/tolerances.hpp
//
// 对拍容差策略（两种口径，输出里两个都算、都打印，不隐藏任何一项）：
//
//   Parity（默认）—— 「跨实现数值一致」口径：
//     C++ 侧是静态 LibTorch 2.15（BLAS=OpenBLAS、stft=nnpack/pocketfft 的 C++ 版本），
//     Python 参考是 torch 2.7.1 轮子（CPU BLAS 走 MKL/oneDNN、cu128 构建）。
//     同一份 TorchScript 图，两套算子的归约顺序不同，逐层误差会这样分布（实测，v5turbo 探针）：
//       bert 8.6e-06 / ge 7.2e-07 / encp 7.2e-07 / cfm 1.2e-06 / vocoder 3.0e-08 / vq,t2s 逐 token 全等
//       ssl          max 3.0e-03  mean 5.2e-05   <- 12 层 transformer，matmul 累加差异
//       refprep.mel2 max 1.0e-04  mean 4.4e-07   <- stft + log(clamp(1e-5))，近零 bin 上 log 放大
//     这两层用「max 阈值 + 平均误差阈值」双条件判定：既允许跨实现尖峰，又不允许整体偏移。
//     下游不受影响：vq 的 codes 与 t2s 的 pred_semantic 均逐 token 完全一致。
//
//     【ssl 容差依据】HuBERT = 卷积特征提取 + 12 层 self-attention，误差主要来自 GEMM 归约顺序：
//       Python 参考是 torch 2.7.1+cu128 轮子（CPU BLAS 走 MKL/oneDNN），C++ 是静态 LibTorch 2.15
//       （链 OpenBLAS）。对照实验：GSV_DISABLE_MKLDNN=1 关掉 oneDNN 后 ssl 仍为 3.000e-03
//       （打开时 3.001e-03）、mel2 仍为 1.033e-04，说明与 oneDNN fast path 无关，是 BLAS 实现差异；
//       12 层残差+LayerNorm 会把每层 ~1e-7 的差异放大到 max 3e-3（mean 仅 5.2e-05）。
//       该差异经 vq 量化后完全消失（codes 逐 token 一致），不影响音质。
//
//     【永不容差】vq 的 codes、t2s 的 pred_semantic：整数张量一律要求逐元素完全一致（含 --strict）。
//
//   Strict—— M1 验收原始口径：浮点 1e-5（vocoder 1e-4），整数逐元素完全一致。
//     用 --strict 打开；会如实把 ssl / mel2 / final_mel 等跨版本敏感层判红。
//
// 判定逻辑在 model::TensorDiff::ok(max, mean)。
// ============================================================================
#pragma once

#include <string>
#include <string_view>

namespace gsv::pipeline {

enum class ToleranceMode {
    Parity,  // 默认：跨实现数值一致（含实测阈值）
    Strict,  // 原始口径：1e-5 / 1e-4
};

struct LayerTolerance {
    double max_abs = 1e-5;  // 最大绝对误差阈值
    double mean_abs = -1.0; // 平均绝对误差阈值；<0 表示不检查均值

    // "max<=1e-2,mean<=1e-4" / "max<=1e-5"
    [[nodiscard]] std::string describe() const;
};

// 全局默认（非跨版本敏感层）
inline constexpr LayerTolerance kToleranceStrict{1e-5, -1.0};
inline constexpr LayerTolerance kToleranceStrictVocoder{1e-4, -1.0};

// 探针层名：ssl / bert / vq / refprep / encp / t2s / cfm / vocoder
[[nodiscard]] LayerTolerance probe_tolerance(std::string_view layer, ToleranceMode mode);

// bundle 键名：ref_ssl / ref_mel2 / ref_final_mel_norm / ref_wav / chunk0_mu / chunk0_prompt ...
[[nodiscard]] LayerTolerance bundle_tolerance(std::string_view key, ToleranceMode mode);

}  // namespace gsv::pipeline
