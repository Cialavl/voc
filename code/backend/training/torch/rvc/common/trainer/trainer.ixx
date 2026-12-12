module;
#include <torch/types.h>

export module rvc.training.trainer;
import std;
import rvc.train;
import rvc.io;

export extern "C++" {

// RVC 训练底模加载格式归一化（P1-3）。
//
// 官方 train/train.py:109-127,263-281 的 load_pretrained_generator 支持两种 .pth：
//   1) savee/webui 格式：{'weight': {...}, 'config': [18 项], 'sr', 'f0', 'version', 'info'}
//      （如 assets/weights/f0G48k_trainbase.pth —— 本工程训练链此前只认这种）
//   2) 官方 download/训练检查点布局：{'model': {...}, 'iteration', 'learning_rate'}
//      （如 assets/pretrained_v2/f0G48k.pth；**无 config、权重是 float16**，含 enc_q）
// 对第 2 种：从权重张量推断 18 项 config、version(v1/v2)、采样率、if_f0 与 spec_channels，
// 写回 checkpoint（weight/config/metadata），之后可照常交给 NetG::load / PosteriorEncoder::load。
//
// 推断依据（RVC 官方模型结构固定，见官方 configs/ 与 models.py）：
//   * text_channels = enc_p.emb_phone.weight.size(1) → 256=v1 / 768=v2
//   * inter_channels = enc_p.emb_phone.weight.size(0)；hidden = enc_p.encoder.attn_layers.0.conv_q.weight.size(0)
//   * filter_channels / kernel = enc_p.encoder.ffn_layers.0.conv_1.weight 的前两维
//   * n_layers = enc_p.encoder.attn_layers.N 数量；upsample 数 = dec.ups.N 数量
//   * upsample_kernel_sizes = dec.ups.N.weight_v.size(2)（weight_norm 原始 schema）
//   * noise_convs.N.weight.size(2) = 2 ×（其后所有 stride 的乘积）→ 后缀乘积签名
//   * spec_channels = enc_q.pre.weight.size(1) → 513(32k)/1025(40k|48k)
//   * emb_g.weight = [n_spk, gin_channels]；dec.conv_pre.weight.size(0) = upsample_initial_channel
//   * if_f0 = 存在 dec.m_source.l_linear.weight（NSF）→ 1，否则 0
// 用「后缀乘积 + upsample kernel + text_channels + spec_channels」去匹配官方 5 种发布配置
// （v1/32k、v1/40k、v1/48k、v2/32k、v2/48k），唯一命中才接受；非官方结构给出明确错误。
//
// 注意：C++ 训练目前是单说话人（sid 恒 0），不需要官方 load_pretrained_generator 的
// emb_g 扩行逻辑（扩行只用于把 N 说话人底模初始化成 M>N 说话人模型）；这里只读取 emb_g 行数。
//
// 本头是 rvc_train 公共 API 的一部分（trainer 与 voc 训练 runner 共用）。

namespace rvc::train {

struct TrainingBaseInfo {
    std::int64_t sample_rate = 0;
    std::int64_t n_fft = 0;
    std::int64_t n_spk = 0;
    std::int64_t if_f0 = 1;
    std::string version = "v2";
    /// true = 官方 download 布局（{model, iteration, learning_rate}，无 config，float16 权重）。
    bool download_layout = false;
    /// true = config 由权重推断写入 checkpoint.config。
    bool inferred_config = false;
    /// 日志用说明（布局 + 推断出的关键字段）。
    std::string layout_note;
};

/// 归一化训练底模：savee 布局原样校验；官方 download 布局从权重推断 config/version/sr/f0
/// 并写回 checkpoint。失败返回错误字符串（不改动调用方的其他状态）。
std::expected<TrainingBaseInfo, std::string> normalize_training_base(
    rvc::io::Checkpoint& checkpoint, const std::string& source_path);

}  // namespace rvc::train

// RVC 纯 C++ 训练循环（rvc_train 公共 API）。
//
// 首版目标：用数据集（rvc::train::build_dataset 产出）微调一个已有底模，
// 只做生成器重建损失（对数 mel L1），导出 savee 格式 .pth（可被「变声」页/CLI 直接加载）。
// 不含 GAN 判别器 / enc_q 后验（推理模型里已删 enc_q），音质不是首版目标。
//
// 性能（P1-8）：use_amp=CUDA fp16 autocast + 手写 GradScaler（默认关）；cache_data_on_device
// 把数据集张量一次性搬 device（默认关）。默认行为保持 fp32 + 每 batch H2D，不改变数值路径。
//
// 底模/判别器（P1-3/P1-4）：底模支持 savee 布局与官方 download 布局（{"model": ...}，无 config、
// float16，从权重推断 version/sr/f0，见 include/rvc/train/base_model.hpp）；判别器按底模版本选
// MPD V1（v1，7 个子判别器）/ MPD V2（v2，9 个）；梯度默认不裁剪，只打印 grad norm。
// 导出 savee 对齐官方 process_ckpt.savee：weight 剔除 enc_q 并转 float16。
//
// 断点续训（P0-1）：每 save_every_epoch 个 epoch 写官方格式 G_/D_ 检查点
// （{model, iteration, optimizer, learning_rate}，Python torch.load + AdamW.load_state_dict 可读）；
// resume=Auto 时启动读目录里数字最大的 G_*.pth，恢复 net_g/net_d + AdamW 状态 + epoch/global_step，
// lr 序列与官方 ExponentialLR 等价（epoch e 的 lr = base*gamma^(e-1)）。
// 与官方的一处有意差异：C++ 在每 epoch 开始按 (seed, epoch) 重置 RNG，使「中断续训」与
// 「不中断训练」逐位可复现；官方只在启动时 seed 一次，官方续训的随机序列与不中断并不一致。
//
// 数据集约定：manifest 由 dataset.hpp 定义；spec 为 natural-log mel，口径与官方
// train/mel_processing.py 一致（center=False + reflect pad (n_fft-hop)/2、sqrt(+2e-7)、
// ln(clamp(,2e-6))、n_mels 32k=80/40k=125/48k=128）。训练损失里的 y_hat_mel 用同一套
// rvc::train::training_mel_params_for_sample_rate()，保证数据集与训练循环口径一致。
// 设备：推荐 CUDA；CPU 也能跑但很慢。

namespace rvc::train {

/// 断点续训模式（官方 train/train.py:246-258 的自动 resume 语义）。
enum class TrainResumeMode {
    Off,   ///< 不读检查点（默认，保持 P0-1 之前的训练行为）
    Auto,  ///< 检查点目录里有 G_*.pth 就续训，没有则从头训练（官方默认行为）
    On,    ///< 必须续训：找不到检查点直接报错
};

/// 训练 AMP（fp16 autocast + GradScaler）三态。
/// 官方没有显式开关：train/train.py:45-46 用 get_training_dtype() 由 configs/config.py:21-66
/// 的 GPU 规则自动决定（CUDA 且 SM>6.1、非 GTX 16 系、显存 >=4GiB -> fp16，否则 fp32；无 CUDA -> fp32）。
/// 本实现在 lib 层等价于 rvc::core::precision 的 PrecisionMode。
enum class TrainAmpMode {
    Auto,  ///< 默认：按官方 GPU 规则自动（= configs/config.py::get_training_dtype 口径）
    On,    ///< 强制 fp16 autocast + GradScaler（仅 CUDA 有效；CPU 上回退 fp32 并 warn）
    Off,   ///< 强制 fp32（旧行为）
};

std::vector<torch::Device> parse_training_devices(std::string_view value);

struct TrainOptions {
    /// C++ 私有数据集清单（build_dataset 产出的 manifest.json）。
    /// 与 filelist_path 二选一（filelist_path 非空时优先；两者都空直接报错）。
    std::string manifest_path;
    /// 官方实验目录产物的 filelist.txt（官方 train.py:428-441 / train/utils.py:298-299）。
    /// 非空时按官方字段直接训练（0_gt_wavs + 3_feature* + 2a_f0 + 2b-f0nsf；sample_rate/if_f0/version
    /// 从底模推断，hubert 维度按 version 校验）。见 rvc/train/official_dataset.hpp。
    std::string filelist_path;
    std::string base_model;      // 初始权重（savee .pth，如 assets/weights/f0G48k_infer.pth）
    std::string discriminator_base; // 可选的官方 D 底模，续训优先使用本实验的 D 检查点
    std::string output_model;    // 导出 .pth（savee 格式，torch.save 兼容）
    // —— 多说话人训练（官方 81eed5e 已有：webui.py:1291-1296 spk_embed_dim=110 + filelist 第 sid 字段；
    //    train/train.py:428-441 sid 传入 net_g；train/data_utils.py:44-53,187-208 sid 入 batch）——
    /// emb_g 行数（= 官方 config.spk_embed_dim）：
    ///   0（默认）= 自动：数据集声明了多说话人（manifest speakers / filelist 带 speaker_name）->
    ///      官方固定 110 行（webui.py:1291-1296，见 rvc::train::kOfficialSpkEmbedDim）；
    ///      单说话人 -> 保持底模 emb_g 行数（与旧行为逐位一致）；
    ///   >0 = 显式覆盖（旧 max(id)+1 行为可用它复现）。
    int n_spk = 0;
    /// 导出 savee 的 speaker_info（id,name）；为空时 trainer 从数据集自动读取（多说话人时）。
    /// 非空且 n_spk>0 时按调用方给的列表校验（旧调用点兼容）。
    std::vector<std::pair<std::int64_t, std::string>> speakers;
    int epochs = 10;
    int batch_size = 2;
    double learning_rate = 1e-4;
    double weight_decay = 0.01;
    /// 梯度裁剪阈值（L2 norm）。默认 0 = **不裁剪**，与官方 train.py:510,525
    /// `commons.clip_grad_value_(params, None)`（只统计 gradient norm，不裁剪）一致；
    /// >0 时沿用旧的 clip_grad_norm_ 行为（保留开关）。
    double grad_clip = 0.0;

    // —— 断点续训（官方 train/utils.py::save_checkpoint + train.py:246-258）——
    /// 官方格式检查点目录（写 G_<global_step>.pth / D_<global_step>.pth）。
    /// 空 = 不写检查点、也不读（默认，保持旧行为）；resume != Off 时若为空则默认用
    /// output_model 所在目录（相当于官方的 logs/<exp>/model_dir）。
    std::string checkpoint_dir;
    /// Off（默认）/ Auto（有 ckpt 就续）/ On（必须续）。
    TrainResumeMode resume = TrainResumeMode::Off;
    /// true：固定文件名 G_2333333.pth / D_2333333.pth（官方 if_latest=1），否则 G_<global_step>.pth。
    bool if_latest = false;
    /// 每 N 个 epoch 写一次官方检查点；0 = 跟随 options.save_every。
    int save_every_epoch = 1;
    /// true：保存检查点时另存 savee 推理模型（<output stem>_e<epoch>_s<global_step>.pth）。
    /// 默认 false = 维持原有「每 save_every epoch 覆盖写 output_model」的行为。
    bool save_every_weights = false;
    // —— P1-8 性能：AMP(fp16) 与 GPU 数据缓存 ——
    /// AMP 三态；默认 Auto = 官方 GPU 规则（train/train.py:45-46 get_training_dtype）。
    /// 仅 CUDA 设备可能启用；CPU 上 Auto/On 都回退 fp32 并打 warning。
    TrainAmpMode amp_mode = TrainAmpMode::Auto;
    /// 兼容旧字段：true 等价 amp_mode=On（显式开启）。false 时以 amp_mode 为准。
    bool use_amp = false;
    /// AMP GradScaler 初始 loss scale（官方默认 65536，默认值保持不变）。极短训练（<~8 step）
    /// 在 65536 下可能全部被跳过；可调低（如 512）让短训练也能产生有效 step。仅 use_amp 时生效。
    float amp_init_scale = 65536.0F;
    /// 把数据集张量一次性搬到训练 device（官方 if_cache_data_in_gpu），每 epoch 只搬一次；
    /// 默认关。缓存字节数超过 cache_data_max_mb 时自动回退 CPU 并打 warning。
    bool cache_data_on_device = false;
    /// device 数据缓存预算（MB）；0 = 不限制（仍受显存自然限制）。默认 2048MB。
    int cache_data_max_mb = 2048;
    double lr_decay = 0.999875;  // 官方 train.lr_decay（ExponentialLR，每 epoch 一次）
    float lambda_mel = 45.0F;    // RVC 常用 c_mel
    int max_segments = 0;        // 0 = 全部；MVP 可限制（内存/时间）
    /// 每步随机裁剪的 spec 帧数；0 = 按官方 configs 的 train.segment_size 换算
    /// （32k=12800/320=40 帧、40k=12800/400=32 帧、48k v1=11520/480=24 帧、48k v2=17280/480=36 帧，
    /// 见 rvc::train::training_segment_size_samples；版本取底模 metadata 的 "version"）。
    int segment_frames = 0;
    int save_every = 1;          // 每 N 个 epoch 存一次
    std::int64_t seed = 1234;
    torch::Device device = torch::kCPU;
    float mel_loss_scale = 1.0F; // 输出 loss 的显示缩放（不影响优化）
    // GAN 微调（移植 RVC 官方 MPD/MSD；判别器权重不落盘，只在训练期用）
    bool use_gan = true;
    float lambda_adv = 1.0F;     // 生成器对抗损失权重（RVC c_adv 通常 1）
    float lambda_fm = 1.0F;      // 特征匹配权重（RVC c_fm=2? 以官方 train.py 为准，集成时校正）
    float disc_lr = 1e-4F;       // 判别器学习率
    int gan_warmup_epochs = 1;   // 前 N 个 epoch 只做 L1（判别器随机初始化，先让生成器稳一下）
    float lambda_rms = 0.5F;     // 响度（RMS）辅助损失权重，抑制训练后音量漂移
    bool use_kl = true;          // 底模含 enc_q 时启用 RVC 官方 KL 损失
    float lambda_kl = 1.0F;      // KL 权重（RVC configs: c_kl=1.0）
    // 高频保持：冻结底模(teacher)对同一输入的输出做高频 mel 蒸馏，防止微调把 12k+ 高频学没
    float lambda_hf = 0.0F;      // 0 = 关闭；建议 1~3
    double hf_cutoff_hz = 0.0;   // 0 = 自动（>=48k: 10000，32k: 8000）
    /// Capture bounded mel previews for progress consumers. Zero disables the copies.
    int mel_preview_interval = 0;
    /// TensorBoard summaries are recorded at steps 0, N, 2N…; zero disables the writer.
    int log_interval = 200;
    std::string tensorboard_dir; // 默认写入检查点目录，没有检查点时写模型同名目录。
    std::vector<torch::Device> devices; // Multiple distinct devices enable synchronous data-parallel training.
};

struct TrainProgress {
    int epoch = 1;       // 1 起
    int epochs = 1;
    int step = 0;        // 当前 epoch 内已完成的 batch 数（1 起）
    int steps = 0;       // 当前 epoch 的 batch 总数
    float loss = 0.0F;        // 当前 step 的 loss
    float mel_loss = 0.0F;    // 当前 step 的 mel L1
    float epoch_loss = 0.0F;  // 当前 epoch 目前为止的平均 loss
    float fraction = 0.0F;    // 总进度 0..1
    std::string stage;        // 阶段文案（"加载数据集" / "训练" / "导出模型"）
    std::int64_t global_step = 0;  // Only nonzero for a completed training batch.
    std::shared_ptr<const TrainMelPreview> preview;
};

/// level: 0=error, 1=warn, 2=info, 3=verbose
using TrainLog = std::function<void(int level, const std::string&)>;
using TrainProgressFn = std::function<void(const TrainProgress&)>;

struct TrainSummary {
    int epochs_done = 0;
    int steps_done = 0;
    float last_loss = 0.0F;
    float last_mel_loss = 0.0F;
    std::string out_path;
    double seconds = 0.0;
    /// 0 = 从头训练；>0 = 从该 epoch 的检查点续训（本次从 epoch+1 开始）。
    int resumed_from_epoch = 0;
    /// 实际使用的检查点目录（为空 = 未启用检查点）。
    std::string checkpoint_dir;
    /// 本次训练是否实际启用了 AMP（CUDA fp16 autocast + GradScaler）。
    bool amp_enabled = false;
    /// 本次实际缓存到 device 的数据量（MB）；0 = 未启用/回退 CPU。
    std::int64_t cached_data_mb = 0;
    /// AMP GradScaler 因非有限梯度跳过的 optimizer step 次数。
    std::int64_t amp_skipped_steps = 0;
    /// 实际执行 optimizer.step() 的生成器步数（被 GradScaler 跳过的步不计入；
    /// 非 AMP 时等于 steps_done）。
    std::int64_t generator_steps_applied = 0;
    /// AMP 决策依据（官方 GPU 规则 / 显式覆盖 / CPU 回退；写日志与 [audit] 用）。
    std::string amp_reason;
    /// 本次训练 emb_g 行数与是否多说话人（savee config[-3] 同口径；runner 审计用）。
    int speaker_rows = 1;
    bool multispeaker = false;
    /// 实际样本来源（"manifest" / "official_filelist"）。
    std::string dataset_source;
};

/// 同步训练（在调用方的工作线程里跑）；取消在 batch/epoch 边界生效。
std::expected<TrainSummary, std::string> train(const TrainOptions& options,
                                               const TrainProgressFn& on_progress,
                                               const TrainLog& on_log,
                                               std::stop_token stop = {});

}  // namespace rvc::train

}
