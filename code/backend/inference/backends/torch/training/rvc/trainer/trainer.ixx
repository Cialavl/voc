module;
#include <torch/types.h>

export module rvc.training.trainer;
import std;
import rvc.train;
export import voc.compute.rvc;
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

std::vector<torch::Device> parse_training_devices(std::string_view value);

struct TrainOptions : TrainPlan {
    torch::Device device = torch::kCPU;
    std::vector<torch::Device> devices;
};

/// 同步训练（在调用方的工作线程里跑）；取消在 batch/epoch 边界生效。
std::expected<TrainSummary, std::string> train(const TrainOptions& options,
                                               const TrainProgressFn& on_progress,
                                               const TrainLog& on_log,
                                               std::stop_token stop = {});

}  // namespace rvc::train

}
