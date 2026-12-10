#pragma once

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

#include "rvc/io/checkpoint.hpp"

#include <cstdint>
#include <expected>
#include <string>

namespace rvc::train {

struct TrainingBaseInfo {
    int64_t sample_rate = 0;
    int64_t n_fft = 0;
    int64_t n_spk = 0;
    int64_t if_f0 = 1;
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