// ============================================================================
// gsv_cpp —— src/model/compare.hpp
//
// 张量对拍：浮点看最大绝对误差，整数（int64/int32/bool）看逐元素是否完全一致。
// t2s 采样不一致时用 int_mismatch_report 打印长度与前 N 个 token 差异。
// ============================================================================
#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <string>

namespace gsv::model {

struct TensorDiff {
    std::string actual_shape;
    std::string expected_shape;
    std::string actual_dtype;
    std::string expected_dtype;
    bool shape_matches = false;
    bool integer = false;             // 整数张量：要求逐元素完全一致
    double max_abs_diff = 0.0;        // 浮点：最大绝对误差；整数：最大差的绝对值（仅用于展示）
    double mean_abs_diff = 0.0;       // 浮点：平均绝对误差（判断是系统性偏差还是个别点）
    double rms_diff = 0.0;            // 浮点：误差的 RMS
    double signal_rms = 0.0;          // 浮点：参考信号的 RMS
    double snr_db = 0.0;              // 浮点：20*log10(signal_rms / rms_diff)
    bool has_snr = false;             // 参考信号为 0 或无误差时不报 SNR
    std::int64_t mismatch_count = 0;  // 整数：不一致元素个数

    [[nodiscard]] bool ok(double tolerance) const { return ok(tolerance, -1.0); }

    // 双条件判定：max 阈值 + 可选的平均误差阈值（mean_tolerance < 0 表示不检查均值）。
    // 跨实现（不同 BLAS/FFT）对拍时用它：允许尖峰，但不允许整体偏移。
    [[nodiscard]] bool ok(double max_tolerance, double mean_tolerance) const {
        if (!shape_matches) {
            return false;
        }
        if (integer) {
            return mismatch_count == 0;
        }
        if (max_abs_diff > max_tolerance) {
            return false;
        }
        return mean_tolerance < 0.0 || mean_abs_diff <= mean_tolerance;
    }

    // 一行摘要："max_err=1.234e-07 shape=[1,768,382] dtype=float32"
    [[nodiscard]] std::string summary() const;
};

TensorDiff compare_tensors(const torch::Tensor& actual, const torch::Tensor& expected);

std::string shape_string(const torch::Tensor& tensor);
std::string dtype_string(const torch::Tensor& tensor);

// 整数张量差异摘要（t2s 采样对不上时用）：长度 + 前 limit 个不一致位置
std::string int_mismatch_report(const torch::Tensor& actual, const torch::Tensor& expected, std::size_t limit = 20);

}  // namespace gsv::model
