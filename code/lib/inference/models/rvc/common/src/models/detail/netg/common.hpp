#pragma once

// net_g（VITS 生成器）推理用的小工具：
//   * WeightMap：折叠 weight_norm 之后的 state_dict（键名与 Python 一致）；
//   * Conv/Linear/LayerNorm 参数结构 + ATen 调用封装。
//
// 这里刻意不继承 torch::nn::Module：推理图是手写的 functional 前向，
// 参数在 load 阶段一次性取出（weight_norm 已折叠），避免 torch::nn 的额外状态。

#include <torch/torch.h>

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace rvc::models::detail::netg {

/// 折叠 weight_norm 之后的生成器权重表（键 = Python state_dict 名）。
using WeightMap = std::unordered_map<std::string, torch::Tensor>;

/// 普通 1-D 卷积（weight_norm 已折叠成 weight）。
struct Conv1dParams {
    torch::Tensor weight;  ///< [out, in, kernel]
    torch::Tensor bias;    ///< [out]；无 bias 的层（dec.conv_post）为 undefined
    int64_t stride = 1;
    int64_t padding = 0;
    int64_t dilation = 1;
    int64_t groups = 1;

    int64_t kernel_size() const { return weight.size(2); }
    int64_t in_channels() const { return weight.size(1); }
    int64_t out_channels() const { return weight.size(0); }
};

/// 转置 1-D 卷积（dec 上采样用，weight_norm 已折叠）。
struct ConvTranspose1dParams {
    torch::Tensor weight;  ///< [in, out, kernel]
    torch::Tensor bias;    ///< [out]；undefined 表示无 bias
    int64_t stride = 1;
    int64_t padding = 0;

    int64_t kernel_size() const { return weight.size(2); }
    int64_t in_channels() const { return weight.size(0); }
    int64_t out_channels() const { return weight.size(1); }
};

/// nn.Linear（enc_p.emb_phone / dec.m_source.l_linear）。
struct LinearParams {
    torch::Tensor weight;  ///< [out, in]
    torch::Tensor bias;    ///< [out] 或 undefined
};

/// 自定义 LayerNorm（infer/module/modules.py::LayerNorm）的仿射参数。
struct LayerNormParams {
    torch::Tensor gamma;
    torch::Tensor beta;
};

/// 构造/校验失败时抛出（Synthesizer::load 会转成 std::expected 的错误串）。
[[noreturn]] void fail(const std::string& message);

/// 把（可能 undefined 的）张量迁到 device 并转换成 dtype；undefined 原样返回。
/// 推理路径只做设备/dtype 搬迁，不做任何 CPU 中转。
inline torch::Tensor move_tensor(const torch::Tensor& tensor, torch::Device device,
                                 torch::ScalarType dtype) {
    return tensor.defined() ? tensor.to(device).to(dtype) : tensor;
}

// 参数整体迁移到 device 并转换成 dtype（undefined 的可选 bias 保持 undefined）。
void move_conv1d_to(Conv1dParams& conv, torch::Device device, torch::ScalarType dtype);
void move_conv_transpose1d_to(ConvTranspose1dParams& conv, torch::Device device,
                              torch::ScalarType dtype);
void move_linear_to(LinearParams& linear, torch::Device device, torch::ScalarType dtype);
void move_layer_norm_to(LayerNormParams& norm, torch::Device device, torch::ScalarType dtype);

/// 取必需权重；缺失 / 非 float32 时报错。
torch::Tensor require(const WeightMap& weights, std::string_view name);

bool has(const WeightMap& weights, std::string_view name);

/// 用 "<prefix>.weight"/"<prefix>.bias" 组装卷积参数。
Conv1dParams make_conv1d(const WeightMap& weights,
                         std::string_view prefix,
                         int64_t padding,
                         int64_t stride = 1,
                         int64_t dilation = 1,
                         int64_t groups = 1);

ConvTranspose1dParams make_conv_transpose1d(const WeightMap& weights,
                                            std::string_view prefix,
                                            int64_t padding,
                                            int64_t stride);

LinearParams make_linear(const WeightMap& weights, std::string_view prefix);

LayerNormParams make_layer_norm(const WeightMap& weights, std::string_view prefix);

// ---- ATen 前向封装（全部在调用方的 NoGradGuard 下执行）----
torch::Tensor conv1d_forward(const torch::Tensor& x, const Conv1dParams& conv);
torch::Tensor conv_transpose1d_forward(const torch::Tensor& x, const ConvTranspose1dParams& conv);
torch::Tensor linear_forward(const torch::Tensor& x, const LinearParams& params);
torch::Tensor embedding_forward(const torch::Tensor& weight, const torch::Tensor& indices);

/// 等价 infer/module/modules.py::LayerNorm.forward：[b, C, T] 上按 C 归一化。
///
/// dtype：直接用 ATen layer_norm 内核。fp16 输入在 CUDA 上内核内部以 fp32 累加统计量
/// （acc_type == float），与 Python 的 F.layer_norm(half) 行为一致，因此不需要手工 upcast
/// —— hand-written 的 LayerNorm 统计量在这里不存在 half 归约误差问题。
torch::Tensor layer_norm_forward(const torch::Tensor& x, const LayerNormParams& params, double eps = 1e-5);

/// commons.sequence_mask(lengths, max_length) → [b, max_length] 的 bool 张量。
torch::Tensor sequence_mask(const torch::Tensor& lengths, int64_t max_length);

/// 在 dim 维两侧补零（before/after 均需 >= 0）。
torch::Tensor pad_dim(const torch::Tensor& x, int64_t dim, int64_t before, int64_t after);

/// 在最后一维两侧补零。
torch::Tensor pad_last_dim(const torch::Tensor& x, int64_t before, int64_t after);

/// F.interpolate(..., mode="linear")（align_corners=False），用于实时路径的帧数对齐。
torch::Tensor interpolate_linear(const torch::Tensor& x, int64_t size);

/// F.interpolate(..., scale_factor=scale, mode="nearest")，只支持整数倍（SineGen 的 uv）。
torch::Tensor upsample_nearest(const torch::Tensor& x, int64_t scale);

/// 张量转 float32 / CPU / contiguous（load 阶段做一次，保证前向走同一条内核路径）。
torch::Tensor as_float_contiguous(const torch::Tensor& tensor);

}  // namespace rvc::models::detail::netg