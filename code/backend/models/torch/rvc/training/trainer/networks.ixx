module;
#include <torch/types.h>

export module rvc.training.networks;
import std;
import rvc.train;
import rvc.io;

export extern "C++" {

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
        std::vector<std::int64_t> periods,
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
    std::int64_t num_discriminators() const;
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
    std::int64_t num_discriminators() const;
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
    std::int64_t num_discriminators() const;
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
    std::expected<std::int64_t, std::string> resize_speaker_embedding(std::int64_t n_spk);

    /// 当前 emb_g 行数（说话人数）。
    std::int64_t speaker_count() const;

    /// 全部可训练参数（去重；requires_grad 已置 true；顺序不保证，但覆盖 state_dict 的全部值）。
    std::vector<torch::Tensor> parameters() const;

    /// 参数字典：键/形状与检查点 weight 完全一致（weight_norm 层是 weight_g/weight_v）。
    /// 值就是 parameters() 里的张量（device/float32）。
    std::unordered_map<std::string, torch::Tensor> state_dict() const;

    torch::Device device() const;
    std::int64_t sample_rate() const;
    std::int64_t if_f0() const;
    std::int64_t inter_channels() const;
    std::int64_t hop_length() const;  // sample_rate / 100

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
    std::int64_t in_channels() const;
    std::int64_t out_channels() const;
    std::int64_t hidden_channels() const;
    std::int64_t gin_channels() const;
    std::int64_t num_layers() const;
    std::int64_t kernel_size() const;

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

}
