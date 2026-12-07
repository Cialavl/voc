#pragma once

// RVC 可训练 net_g（VITS 生成器）——纯 C++/LibTorch 训练链的模型层。
//
// 与推理实现（rvc::models::Synthesizer / src/models/detail/netg）共享同一套参数结构与
// 数值路径，但这里是"可训练"版本：
//   * 参数是 requires_grad=true 的叶子张量，可以反向传播；
//   * 前向不包 NoGradGuard，允许 autograd；
//   * 训练前向沿用推理管线：phone(50 Hz) ×2 最近邻插值到 100 Hz → enc_p → z_p
//     → flow(reverse) → dec；支持 v1(256)/v2(768)、f0/nono。
//
// 参数表示（重要）：
//   * 保持检查点的原始 state_dict schema：weight_norm 层保留 weight_g + weight_v（都可训练），
//     其余层是普通 weight/bias/gamma/beta；因此 state_dict() 的键/形状与检查点 weight 完全一致，
//     trainer 用 io::save_checkpoint 存出的模型可以直接被推理链 Synthesizer::load 加载
//     （推理 load 会对 weight_g/weight_v 做折叠）；
//   * 前向每一步用与 rvc::models::fold_weight_norm 完全相同的表达式折叠：
//       w = v * (g / ||v||_2)   （||.|| 沿 dim 0 以外的所有维度，keepdim）
//     初始 g/v（来自检查点）折叠出的权重与推理 load 的折叠结果逐位一致，所以与
//     rvc::models::Synthesizer::infer_stages 的逐阶段对齐不受影响。
//
// 约定：
//   * load() 之后所有参数都在 device 上、float32；
//   * 输入是"原始 50 Hz HuBERT 帧"，内部自动 ×2 插值到 100 Hz；
//   * pitch/pitchf 的长度是 100 Hz 帧数（= phone 的 padding 后帧数 × 2）；
//   * noise/source_noise 可选注入（对齐推理用）；未定义时内部 randn。

#include <rvc/io/checkpoint.hpp>

#include <torch/torch.h>

#include <cstdint>
#include <expected>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace rvc::train {

class NetG {
 public:
    struct Output {
        torch::Tensor audio;   ///< [B, 1, T100 * hop_length] @ sample_rate
        torch::Tensor m_p;     ///< enc_p 均值 [B, inter_channels, T100]
        torch::Tensor logs_p;  ///< enc_p 对数方差 [B, inter_channels, T100]
        torch::Tensor z_p;     ///< flow 输入 [B, inter_channels, T100]
        torch::Tensor z;       ///< flow reverse 输出 [B, inter_channels, T100]
        torch::Tensor x_mask;  ///< 帧掩码 [B, 1, T100]
    };

    /// 从 .pth 检查点加载（weight/config/metadata）。
    /// 参数统一搬到 device、转 float32，并置 requires_grad=true；
    /// weight_norm 保持 weight_g/weight_v 原始表示（前向时折叠）。
    static std::expected<std::unique_ptr<NetG>, std::string> load(
        const rvc::io::Checkpoint& checkpoint, torch::Device device);

    /// 训练前向（保留 autograd；调用方不要在外层套 NoGradGuard）。
    ///
    /// phone:         [B, T50, C] 原始 HuBERT 帧（50 Hz；C = 768(v2) / 256(v1)）
    /// phone_lengths: [B] int64，50 Hz 帧数（内部 ×2 作为 100 Hz 的 x_mask 长度）
    /// pitch:         [B, T100] int64，emb_pitch 粗量化音高（if_f0==0 时可传空）
    /// pitchf:        [B, T100] float32，dec 的 SineGen 连续 f0（if_f0==0 时可传空）
    /// sid:           [B] int64，说话人 id
    /// noise:         可选 [B, inter_channels, T100] z 噪声（未定义则内部 randn）
    /// source_noise:  可选 [B, T100 * upp, 1] 谐波源噪声（未定义则内部 randn，
    ///                与 Python SineGen 的 randn_like(sine_waves) 位置一致）
    Output forward(const torch::Tensor& phone,
                   const torch::Tensor& phone_lengths,
                   const torch::Tensor& pitch,
                   const torch::Tensor& pitchf,
                   const torch::Tensor& sid,
                   const torch::Tensor& noise = torch::Tensor(),
                   const torch::Tensor& source_noise = torch::Tensor()) const;

    // ---- 官方 RVC 训练前向的分解 API（train/train.py；forward() 保持推理语义不变）----
    //
    // 官方训练前向与推理不同：
    //   z, m_q, logs_q, y_mask = enc_q(spec, spec_lengths, g)
    //   m_p, logs_p, x_mask    = enc_p(phone×2, pitch, phone_lengths)
    //   z_p = flow(z, y_mask, g)      # flow 正方向 z → z_p
    //   o   = dec(z, pitchf, g)       # dec 吃后验 z（训练时随机切片，这里由调用方决定）
    //   KL  = kl_loss(z_p, logs_q, m_p, logs_p, y_mask)
    // 这些都是可微的（不包 NoGradGuard），device/dtype 与 forward() 一致。

    /// enc_p 先验（只跑 enc_p）：phone 50Hz → ×2 最近邻插值到 100Hz → enc_p(pitch)。
    struct Prior {
        torch::Tensor m_p;     ///< [B, inter_channels, T100]
        torch::Tensor logs_p;  ///< [B, inter_channels, T100]
        torch::Tensor x_mask;  ///< [B, 1, T100]
    };

    /// phone: [B,T50,C] 原始 HuBERT 帧；phone_lengths: [B] 50Hz 帧数；
    /// pitch: [B,T100] int64（if_f0；nono 传空）。
    Prior prior(const torch::Tensor& phone,
                const torch::Tensor& phone_lengths,
                const torch::Tensor& pitch) const;

    /// flow 正方向 z → z_p（ResidualCouplingBlock.forward(reverse=False)）。
    /// z: [B, inter_channels, T]；y_mask: [B,1,T]（enc_q 的 y_mask）。
    torch::Tensor flow_forward(const torch::Tensor& z,
                               const torch::Tensor& y_mask,
                               const torch::Tensor& g) const;

    /// flow 反方向 z_p → z（推理方向；forward() 内部用的就是它）。
    torch::Tensor flow_reverse(const torch::Tensor& z_p,
                               const torch::Tensor& x_mask,
                               const torch::Tensor& g) const;

    /// 解码器前向（Generator.forward）：z [B,inter,T]；pitchf [B,T]（if_f0；nono 传空）；
    /// g: [B, gin, 1]；source_noise 可选 [B, T*upp, 1]（SineGen 的 randn_like，对齐参考用；
    /// 训练缺省内部 randn）。
    torch::Tensor dec(const torch::Tensor& z,
                      const torch::Tensor& pitchf,
                      const torch::Tensor& g,
                      const torch::Tensor& source_noise = torch::Tensor()) const;

    /// generator 侧 speaker embedding：emb_g(sid).unsqueeze(-1) → [B, gin_channels, 1]。
    /// trainer 训练 GAN/KL 时，flow/dec 的 g 与 enc_q 的 g 必须来自同一个 embedding，
    /// 这里直接复用 emb_g 参数（requires_grad，梯度会回传到 emb_g.weight）。
    torch::Tensor speaker_embedding(const torch::Tensor& sid) const;

    /// 把 emb_g.weight 调整为 n_spk 行（一维行数 = 说话人数；>=1）：
    ///   - 已等于 n_spk：幂等返回旧行数；
    ///   - 扩容：保留旧行，新行用原**最后一行**初始化（确定性；新说话人从同一已知嵌入出发，
    ///     由训练区分；避免随机初始化破坏短训练）；
    ///   - 缩容：保留前 n_spk 行（丢弃末尾行；换底模/续训场景由调用方决定是否接受）。
    /// 会同步更新内部 config.spk_embed_dim 并重建参数列表（顺序与 load 时一致的按名排序），
    /// **必须在创建优化器之前调用**（AdamW 状态按参数顺序匹配）。返回调整前的行数。
    std::expected<int64_t, std::string> resize_speaker_embedding(int64_t n_spk);

    /// 当前 emb_g 行数（说话人数）。
    int64_t speaker_count() const;

    /// 全部可训练参数（去重；requires_grad 已置 true；顺序不保证，但覆盖 state_dict 的全部值）。
    std::vector<torch::Tensor> parameters() const;

    /// 参数字典：键/形状与检查点 weight 完全一致（weight_norm 层是 weight_g/weight_v）。
    /// 值就是 parameters() 里的张量（device/float32）。
    std::unordered_map<std::string, torch::Tensor> state_dict() const;

    torch::Device device() const;
    int64_t sample_rate() const;
    int64_t if_f0() const;
    int64_t inter_channels() const;
    int64_t hop_length() const;  // sample_rate / 100

    /// eval/train 开关（本实现没有 dropout/batchnorm，只记录状态，方便 trainer 统一调用）。
    void train_mode(bool training);
    bool training() const;

    ~NetG();
    NetG(NetG&&) noexcept;
    NetG& operator=(NetG&&) noexcept;
    NetG(const NetG&) = delete;
    NetG& operator=(const NetG&) = delete;

 private:
    struct Impl;
    explicit NetG(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace rvc::train
