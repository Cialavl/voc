#pragma once

// RVC 训练链 PosteriorEncoder（enc_q）+ KL 损失 —— 纯 C++/LibTorch 实现。
//
// 对应 Python（RVC 仓库）：
//   infer/module/models.py::PosteriorEncoder
//       pre  : nn.Conv1d(in_channels, hidden_channels, 1)            （普通卷积 weight/bias）
//       enc  : modules.WN(hidden_channels, kernel_size=5, dilation_rate=1, n_layers=16,
//                         gin_channels=256)                          （内部全部 weight_norm）
//       proj : nn.Conv1d(hidden_channels, out_channels * 2, 1)       （普通卷积 weight/bias）
//   SynthesizerTrnMs256NSFsid / SynthesizerTrnMs768NSFsid 里：
//       self.enc_q = PosteriorEncoder(spec_channels, inter_channels, hidden_channels, 5, 1, 16,
//                                     gin_channels=gin_channels)
//   train/losses.py::kl_loss
//
// 重要：enc_q 的输入是 **线性幅度谱** [B, spec_channels, T]（48k 模型 spec_channels=1025，
// 来自 filter_length/2+1），不是 128 通道 log-mel。128-bin mel 只用于 mel loss，与 enc_q 无关。
//
// 参数 schema 与 Python state_dict 完全一致（可直接对齐/加载）：
//   pre.weight / pre.bias、proj.weight / proj.bias 是普通张量；
//   enc.cond_layer / enc.in_layers.i / enc.res_skip_layers.i 是 weight_norm 层，
//   保留 weight_g / weight_v / bias 原始键（训练时每步折叠：w = v * (g / ||v||_2, dim=0)，
//   与推理链 rvc::models::fold_weight_norm 的表达式逐位一致）。
// 因此 state_dict() 的键/形状与 Python enc_q.state_dict() 相同，parameters() 包含全部 103 个张量。
//
// load() 支持两种检查点：
//   1) weight 表里直接有 enc_q.* （WebUI/训练格式 .pth，G 的其余键忽略）；
//   2) download 格式（{"model": 权重 dict, "iteration", "learning_rate"}，如
//      assets/pretrained_v2/f0G48k.pth）——从 metadata["model"] 里取 enc_q.*。
//   权重统一转 float32、搬到 device、置 requires_grad=true（weight_norm 的 g/v 保持原始 schema）。

#include <rvc/io/checkpoint.hpp>

#include <torch/torch.h>

#include <cstdint>
#include <expected>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace rvc::train {

class PosteriorEncoder {
 public:
    struct Output {
        torch::Tensor z;        ///< [B, out_channels, T]，采样后的后验
        torch::Tensor m_q;      ///< [B, out_channels, T] 后验均值
        torch::Tensor logs_q;   ///< [B, out_channels, T] 后验对数标准差
        torch::Tensor y_mask;   ///< [B, 1, T] 帧掩码（= sequence_mask(spec_lengths, T)）
    };

    /// 从检查点加载 enc_q（权重键前缀 enc_q.*）。失败返回错误字符串。
    static std::expected<std::unique_ptr<PosteriorEncoder>, std::string> load(
        const rvc::io::Checkpoint& checkpoint, torch::Device device);

    /// 训练前向（保留 autograd；不要在外层套 NoGradGuard）。
    /// spec:         [B, in_channels, T] 线性幅度谱（in_channels 由权重决定，48k 模型 = 1025）
    /// spec_lengths: [B] int64，有效帧数（内部 sequence_mask）
    /// g:            [B, gin_channels, 1] speaker embedding（缺省 gin 时可为空张量）
    /// noise:        可选 [B, out_channels, T] 后验采样噪声（对齐 Python 参考用；未定义则内部
    ///               randn_like，等价 Python 的 torch.randn_like(m)）
    Output forward(const torch::Tensor& spec,
                   const torch::Tensor& spec_lengths,
                   const torch::Tensor& g,
                   const torch::Tensor& noise = torch::Tensor()) const;

    /// 全部可训练参数（103 个：pre/proj 的 weight/bias + WN 的 weight_g/weight_v/bias；
    /// requires_grad 已置 true，去重）。
    std::vector<torch::Tensor> parameters() const;

    /// 与 Python enc_q.state_dict() 键完全一致（已去掉 enc_q. 前缀）。
    std::unordered_map<std::string, torch::Tensor> state_dict() const;

    torch::Device device() const;
    int64_t in_channels() const;
    int64_t out_channels() const;
    int64_t hidden_channels() const;
    int64_t gin_channels() const;
    int64_t num_layers() const;
    int64_t kernel_size() const;

    /// enc_q 没有 dropout/batchnorm；只记录状态，方便 trainer 统一调用。
    void train_mode(bool training);
    bool training() const;

    ~PosteriorEncoder();
    PosteriorEncoder(PosteriorEncoder&&) noexcept;
    PosteriorEncoder& operator=(PosteriorEncoder&&) noexcept;
    PosteriorEncoder(const PosteriorEncoder&) = delete;
    PosteriorEncoder& operator=(const PosteriorEncoder&) = delete;

 private:
    struct Impl;
    explicit PosteriorEncoder(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

/// train/losses.py::kl_loss：
///   kl = logs_p - logs_q - 0.5
///   kl += 0.5 * ((z_p - m_p) ** 2) * exp(-2 * logs_p)
///   l = sum(kl * z_mask) / sum(z_mask)
/// 注意 z_mask 的形状通常是 [B, 1, T]（广播到 [B, C, T]），分母是 z_mask.sum()（只数 mask 元素），
/// 与 Python 完全一致。
torch::Tensor kl_loss(const torch::Tensor& z_p,
                      const torch::Tensor& logs_q,
                      const torch::Tensor& m_p,
                      const torch::Tensor& logs_p,
                      const torch::Tensor& z_mask);

}  // namespace rvc::train
