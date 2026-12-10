#pragma once

// RVC 官方判别器 MPD/MSD + GAN 损失（纯 C++/LibTorch）。
//
// 对应 Python（本仓库 RVC 参考实现）：
//   infer/module/models.py::MultiPeriodDiscriminator（V1：1×S + 6×P，periods 2/3/5/7/11/17）
//   infer/module/models.py::MultiPeriodDiscriminatorV2（官方 RVC v2 训练结构：
//       1×S + 8×P，periods 2/3/5/7/11/17/23/37）
//   DiscriminatorS / DiscriminatorP 的 weight_norm / spectral_norm 结构
//   MultiScaleDiscriminator 来自官方 infer/lib/train/models.py：
//       3 × DiscriminatorS，scale 之间用 nn.AvgPool1d(4, 2, 2) 下采样（第一个 scale 用原始音频）
//   train/losses.py::feature_loss / discriminator_loss / generator_loss
//
// 官方 train.py 的默认配置是 use_spectral_norm=False + MultiPeriodDiscriminatorV2
// （即全部 weight_norm）；spectral_norm 版本（create(..., true)）保留用于实验，
// 本文件里的 spectral_norm 是按 PyTorch legacy 实现手写的等价版本。
//
// 结构与参数 schema 与 Python state_dict 完全一致（可直接 load_state_dict 读 Python dump）：
//   * weight_norm（legacy）层：<prefix>.weight_g / <prefix>.weight_v / <prefix>.bias
//     （weight_g 与 weight_v 同 rank，dim0 维为 1；前向时 w = v * (g / ||v||_2, dim=0)）
//   * spectral_norm（legacy）层：<prefix>.weight_orig / <prefix>.weight_u / <prefix>.weight_v / <prefix>.bias
//     （weight_u/weight_v 是 buffer，不在 parameters() 里；训练模式下每次 forward 前做 1 次
//      power iteration 并原地更新 u/v，等价 torch.nn.utils.spectral_norm(n_power_iterations=1,
//      eps=1e-12, dim=0)；eval 模式用缓存的 u/v）
//
// 说明：本工程使用的 LibTorch 2.15 C++ API 没有 torch::nn::utils::spectral_norm /
// weight_norm，所以这里按 PyTorch 2.4.1 的 legacy 实现手写了等价逻辑（power iteration +
// 同样的 state_dict 键名），数值与 Python 参考逐层对齐（见 test/test_train_discriminators.cpp）。
//
// 用法（trainer 集成）：
//   auto mpd = MultiPeriodDiscriminator::create(device);   // 或 create(device, true) = spectral_norm 版本
//   auto out_real = mpd->forward(real_audio);              // audio [B, 1, T]
//   auto out_fake = mpd->forward(fake_audio);
//   // out.logits: 每个子判别器 [B, L]；out.feats: 每个子判别器的逐层 feature map
//   auto d_loss = discriminator_loss(out_real.logits, out_fake.logits).loss;
//   auto g_loss = generator_loss(out_fake.logits).loss;
//   auto fm_loss = feature_loss(out_real.feats, out_fake.feats);
//   // d_loss.backward() / g_loss.backward() 之前不要套 NoGradGuard；
//   // 判别器参数 -> mpd->parameters()（weight_norm 的 g/v、spectral_norm 的 weight_orig、bias）
//
// 注意：spectral_norm 的 u/v 更新是 forward 的副作用（与 Python 一致）；训练时通常每步对
// real/fake 各跑一次 forward。若需要若干个 forward 之后再反传，PyTorch 的 SN 也是这样做的
// （每次 power iteration 后会 clone u/v 供当次前向使用）。

#include <torch/torch.h>

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace rvc::train {

/// 判别器前向输出：每个子判别器一个 logits 与逐层 fmap。
struct DiscriminatorOutput {
    std::vector<torch::Tensor> logits;              ///< 每个子判别器 [B, L]
    std::vector<std::vector<torch::Tensor>> feats;  ///< 每个子判别器的 fmap 列表（含 conv_post）
};

/// MultiPeriodDiscriminator（RVC v1）：1 × DiscriminatorS + 6 × DiscriminatorP（period 2/3/5/7/11/17）。
class MultiPeriodDiscriminator {
 public:
    /// RVC v1 结构：periods = [2, 3, 5, 7, 11, 17]。
    /// 随机初始化（与 Python 构造顺序/默认 init 一致；可用 torch::manual_seed 固定）。
    /// use_spectral_norm=true 时所有卷积改用 spectral_norm（Python MPD(use_spectral_norm=True)）。
    static std::unique_ptr<MultiPeriodDiscriminator> create(torch::Device device,
                                                            bool use_spectral_norm = false);

    /// 自定义 periods 的 MPD（官方 RVC v2 训练用 [2,3,5,7,11,17,23,37]；v1 为 6 个 period）。
    /// 结构始终是 1 × DiscriminatorS + periods.size() × DiscriminatorP。
    static std::unique_ptr<MultiPeriodDiscriminator> create_with_periods(
        torch::Device device,
        std::vector<int64_t> periods,
        bool use_spectral_norm = false);
    ~MultiPeriodDiscriminator();
    MultiPeriodDiscriminator(MultiPeriodDiscriminator&&) noexcept;
    MultiPeriodDiscriminator& operator=(MultiPeriodDiscriminator&&) noexcept;
    MultiPeriodDiscriminator(const MultiPeriodDiscriminator&) = delete;
    MultiPeriodDiscriminator& operator=(const MultiPeriodDiscriminator&) = delete;

    /// audio: [B, 1, T] float32；返回每个子判别器的 logits 与逐层 fmap。
    /// 训练模式下 spectral_norm 会更新 u/v（与 Python 相同的副作用）。
    DiscriminatorOutput forward(const torch::Tensor& audio);

    /// 可训练参数（weight_g/weight_v/bias 或 weight_orig/bias；requires_grad 已置 true，去重）。
    std::vector<torch::Tensor> parameters() const;

    /// 与 Python state_dict 键名一致（含 spectral_norm 的 weight_u/weight_v buffers）。
    std::unordered_map<std::string, torch::Tensor> state_dict() const;

    /// 按 Python state_dict 加载（strict=true 时校验键集合/形状完全一致）。
    void load_state_dict(const std::unordered_map<std::string, torch::Tensor>& state,
                         bool strict = true);

    torch::Device device() const;
    int64_t num_discriminators() const;
    void train_mode(bool training);
    bool training() const;

 private:
    struct Impl;
    explicit MultiPeriodDiscriminator(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

/// MultiPeriodDiscriminatorV2（RVC v2 官方训练结构，
/// infer/module/models.py:958 MultiPeriodDiscriminatorV2）：
/// 1 × DiscriminatorS + 8 × DiscriminatorP（periods [2,3,5,7,11,17,23,37]）。
/// 官方 train.py 用 use_spectral_norm=False（全部 weight_norm）；spectral_norm 版本保留以便实验。
class MultiPeriodDiscriminatorV2 {
 public:
    static std::unique_ptr<MultiPeriodDiscriminatorV2> create(torch::Device device,
                                                              bool use_spectral_norm = false);
    ~MultiPeriodDiscriminatorV2();
    MultiPeriodDiscriminatorV2(MultiPeriodDiscriminatorV2&&) noexcept;
    MultiPeriodDiscriminatorV2& operator=(MultiPeriodDiscriminatorV2&&) noexcept;
    MultiPeriodDiscriminatorV2(const MultiPeriodDiscriminatorV2&) = delete;
    MultiPeriodDiscriminatorV2& operator=(const MultiPeriodDiscriminatorV2&) = delete;

    /// audio: [B, 1, T] float32；返回 9 个子判别器的 logits 与逐层 fmap。
    DiscriminatorOutput forward(const torch::Tensor& audio);
    std::vector<torch::Tensor> parameters() const;
    std::unordered_map<std::string, torch::Tensor> state_dict() const;
    void load_state_dict(const std::unordered_map<std::string, torch::Tensor>& state,
                         bool strict = true);
    torch::Device device() const;
    int64_t num_discriminators() const;
    void train_mode(bool training);
    bool training() const;

 private:
    explicit MultiPeriodDiscriminatorV2(std::unique_ptr<MultiPeriodDiscriminator> impl);
    std::unique_ptr<MultiPeriodDiscriminator> impl_;
};

/// MultiScaleDiscriminator：3 × DiscriminatorS，scale 之间 AvgPool1d(4,2,2)。
class MultiScaleDiscriminator {
 public:
    /// 随机初始化。use_spectral_norm=true 时 3 个子判别器都用 spectral_norm
    /// （官方 Python MultiScaleDiscriminator 没有该开关，默认 weight_norm；这里保留扩展）。
    static std::unique_ptr<MultiScaleDiscriminator> create(torch::Device device,
                                                           bool use_spectral_norm = false);
    ~MultiScaleDiscriminator();
    MultiScaleDiscriminator(MultiScaleDiscriminator&&) noexcept;
    MultiScaleDiscriminator& operator=(MultiScaleDiscriminator&&) noexcept;
    MultiScaleDiscriminator(const MultiScaleDiscriminator&) = delete;
    MultiScaleDiscriminator& operator=(const MultiScaleDiscriminator&) = delete;

    /// audio: [B, 1, T] float32；按 scale 依次 AvgPool 后送入对应的 DiscriminatorS。
    DiscriminatorOutput forward(const torch::Tensor& audio);

    std::vector<torch::Tensor> parameters() const;
    std::unordered_map<std::string, torch::Tensor> state_dict() const;
    void load_state_dict(const std::unordered_map<std::string, torch::Tensor>& state,
                         bool strict = true);

    torch::Device device() const;
    int64_t num_discriminators() const;
    void train_mode(bool training);
    bool training() const;

 private:
    struct Impl;
    explicit MultiScaleDiscriminator(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

// ============================================================================
// GAN 损失（train/losses.py）
// ============================================================================

/// feature_loss：sum_{disc, layer} mean(|detach(fmap_r) - fmap_g|) * 2。
torch::Tensor feature_loss(const std::vector<std::vector<torch::Tensor>>& fmap_r,
                           const std::vector<std::vector<torch::Tensor>>& fmap_g);

/// discriminator_loss 结果：loss 为标量张量；real/fake 是每个子判别器的 .item() 记录
/// （与 Python 返回的 r_losses / g_losses 一致，便于日志）。
struct DiscriminatorLoss {
    torch::Tensor loss;
    std::vector<double> real;
    std::vector<double> fake;
};

/// discriminator_loss：sum_disc [ mean((1 - d_real)^2) + mean(d_fake^2) ]。
DiscriminatorLoss discriminator_loss(const std::vector<torch::Tensor>& disc_real_outputs,
                                     const std::vector<torch::Tensor>& disc_generated_outputs);

/// generator_loss 结果：loss 为标量张量；values 是每个子判别器的分项（未 reduce 成 double）。
struct GeneratorLoss {
    torch::Tensor loss;
    std::vector<torch::Tensor> values;
};

/// generator_loss：sum_disc mean((1 - d_fake)^2)。
GeneratorLoss generator_loss(const std::vector<torch::Tensor>& disc_outputs);

// 便捷重载：直接吃 forward() 的 DiscriminatorOutput。
torch::Tensor feature_loss(const DiscriminatorOutput& real, const DiscriminatorOutput& fake);
DiscriminatorLoss discriminator_loss(const DiscriminatorOutput& real, const DiscriminatorOutput& fake);
GeneratorLoss generator_loss(const DiscriminatorOutput& fake);

}  // namespace rvc::train
