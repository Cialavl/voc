#pragma once

// RMVPE 的 E2E 网络（对应 infer/rmvpe.py 的 E2E / DeepUnet / ConvBlockRes 等）。
//
// 仅供 rvc::models::Rmvpe 内部使用：
//   rmvpe.pt 的 741 个张量是 float16，Python 侧 load_state_dict 到 float32 模型时
//   逐元素精确转换，这里同样先转 float32；
//   权重展开成普通 torch::Tensor（不做 Module 注册），前向直接用 ATen 函数拼，
//   便于逐层对照 Python 中间量。GRU 直接用 at::gru（与 nn.GRU.forward 同一个 kernel）。
//
// 设备/精度：所有权重/参数都能通过 to(device, dtype) 迁移并转成 float32/float16；
// 前向按输入张量所在设备/精度计算，由上层（rvc::models::Rmvpe）负责把输入与权重
// 统一到同一 device/dtype。GPU + float16 时 cuDNN 的 BN/GRU 内部仍以 float32 累加。
//
// 结构（E2E(4, 1, (2, 2))）：
//   DeepUnet(encoder 5 层 + intermediate 4 层 + decoder 5 层)
//     → Conv2d(16 → 3, 3x3, pad 1)
//     → transpose(1, 2).flatten(-2)                       // [1, T, 384]
//     → BiGRU(384 → 256*2, batch_first, bidirectional)     // [1, T, 512]
//     → Linear(512 → 360) → Sigmoid                       // [1, T, 360]

#include <torch/torch.h>

#include <expected>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rvc::models::detail {

/// Conv2d 权重。RMVPE 的 3x3 卷积无 bias；1x1 shortcut 与 cnn 有 bias。
struct Conv2dWeights {
    torch::Tensor weight;
    std::optional<torch::Tensor> bias;

    /// 普通 3x3 卷积（stride 1，padding 1）。
    torch::Tensor forward(const torch::Tensor& input) const;
    /// 1x1 shortcut 卷积（stride 1，padding 0）。
    torch::Tensor forward_pointwise(const torch::Tensor& input) const;
    /// 转置卷积（decoder 上采样：kernel 3，stride 2，padding 1，output_padding 1）。
    torch::Tensor forward_transposed(const torch::Tensor& input) const;

    /// 本结构持有的全部张量（设备/精度迁移与校验用）。
    std::vector<torch::Tensor*> mutable_tensors();
};

/// BatchNorm2d 推理参数（eval：running_mean / running_var）。
struct BatchNorm2dWeights {
    torch::Tensor weight;
    torch::Tensor bias;
    torch::Tensor running_mean;
    torch::Tensor running_var;

    torch::Tensor forward(const torch::Tensor& input) const;
    std::vector<torch::Tensor*> mutable_tensors();
};

/// ConvBlockRes：conv → bn → relu → conv → bn → relu，再加残差（shortcut 或直连）。
struct ConvBlockResWeights {
    Conv2dWeights conv0;
    BatchNorm2dWeights bn0;
    Conv2dWeights conv1;
    BatchNorm2dWeights bn1;
    std::optional<Conv2dWeights> shortcut;

    torch::Tensor forward(const torch::Tensor& input) const;
    std::vector<torch::Tensor*> mutable_tensors();
};

/// ResEncoderBlock：n_blocks 个 ConvBlockRes；kernel_size 非空时再接 AvgPool2d(2, 2)。
struct ResEncoderBlockWeights {
    std::vector<ConvBlockResWeights> convs;
    bool pool = false;

    /// 返回 (卷积块输出, 池化输出)；pool == false 时第二项为空张量。
    std::pair<torch::Tensor, torch::Tensor> forward(const torch::Tensor& input) const;
    /// 只跑卷积块（Intermediate 用，无池化）。
    torch::Tensor forward_convs(const torch::Tensor& input) const;
    std::vector<torch::Tensor*> mutable_tensors();
};

/// ResDecoderBlock：ConvTranspose2d+BN+ReLU → 与 encoder 侧 concat → n_blocks 个 ConvBlockRes。
struct ResDecoderBlockWeights {
    Conv2dWeights up;
    BatchNorm2dWeights bn;
    std::vector<ConvBlockResWeights> convs;

    torch::Tensor forward(const torch::Tensor& input, const torch::Tensor& concat) const;
    std::vector<torch::Tensor*> mutable_tensors();
};

/// 完整 E2E 网络。
class E2eModel {
 public:
    E2eModel() = default;

    /// 从 rmvpe.pt 的 state_dict（键名 "unet.*" / "cnn.*" / "fc.*"）构建；失败返回错误说明。
    static std::expected<E2eModel, std::string> load(
        const std::unordered_map<std::string, torch::Tensor>& state_dict);

    /// mel: [1, 128, T]（T 必须是 32 的倍数）→ salience: [1, T, 360]。
    /// 输入与权重必须在同一设备、同一 dtype 上（由 Rmvpe::Impl 保证）。
    torch::Tensor forward(const torch::Tensor& mel) const;

    /// 把全部权重迁移到 device 并统一转成 dtype（kFloat32 / kFloat16）；
    /// 同一设备/精度上重复调用是幂等的。
    /// CUDA + cuDNN 下会把 BiGRU 扁平权重重新 flatten 到单块 storage
    /// （等价 nn.RNN.flatten_parameters()），避免 cuDNN 每次前向重新 compact。
    void to(const torch::Device& device, torch::ScalarType dtype);

 private:
    std::vector<torch::Tensor*> mutable_tensors();

    BatchNorm2dWeights encoder_bn_;
    std::vector<ResEncoderBlockWeights> encoder_layers_;
    std::vector<ResEncoderBlockWeights> intermediate_layers_;
    std::vector<ResDecoderBlockWeights> decoder_layers_;
    Conv2dWeights cnn_;
    /// BiGRU(384, 256, 1 层, bidirectional) 的扁平权重，顺序与 PyTorch nn.GRU 一致：
    /// [weight_ih_l0, weight_hh_l0, bias_ih_l0, bias_hh_l0,
    ///  weight_ih_l0_reverse, weight_hh_l0_reverse, bias_ih_l0_reverse, bias_hh_l0_reverse]。
    std::vector<torch::Tensor> gru_params_;
    torch::Tensor fc_weight_;
    torch::Tensor fc_bias_;
};

}  // namespace rvc::models::detail
