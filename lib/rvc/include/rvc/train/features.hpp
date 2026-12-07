#pragma once

// RVC 训练链公共特征工具（mel / f0 pitch / 帧对齐）。
//
// 依据（官方 RVC = 工作区内 Retrieval-based-Voice-Conversion-WebUI）：
//   - train/mel_processing.py::spectrogram_torch / mel_spectrogram_torch / spec_to_mel_torch
//       reflect pad (n_fft-hop)/2 → torch.stft(center=False) → sqrt(re²+im²+2e-7)
//       → librosa.filters.mel(htk=False, norm="slaney") → ln(clamp(x, min=2e-6))
//   - configs/{v1,v2}/*.json：n_fft/win/hop/n_mel_channels/segment_size 按采样率
//       （32k：1024/320/80；40k：2048/400/125；48k：2048/480/128；
//        segment_size 32k=12800、40k=12800、48k v1=11520、48k v2=17280）
//   - infer/vc/pipeline.py::get_f0（f0 → coarse/fine pitch，fmin=50/fmax=1100/255 bins）
//   - infer/vc/pipeline.py::pipeline（hubert 50Hz 特征 → 2x 上采样到 100Hz 后截断到 spec 帧数）
//
// 精度说明：log_mel_spectrogram 内部固定用 float64 计算（STFT、幅度、mel 矩阵乘、log），
// 最后转回输入 dtype。原因：参考端（Python float64）与本实现只有 mel 前端这一步可能因
// float32 FFT 的舍入在低能量 bin 上产生 >1e-3 dB 的差异；内部 float64 后与参考可对齐到
// ~1e-6 dB。mel 只占训练耗时很小一部分，且通常可缓存/预计算。
//
// 窗精度：官方 mel_processing.py 的 hann 窗按 float32 创建（torch.hann_window(win).to(y.dtype)），
// 该 float32 窗值随 torch 版本/CPU 向量化实现有 1 ulp 级差异，经 ln 在低能量 mel bin 上会被
// 放大到 ~1e-4~8e-4（官方自身 float32↔float64 参考也差 3.5e-4）。本实现用 double 窗 =
// 官方公式的精确数学实现：与「官方代码 + double 窗」参考在 float32 输出上逐位一致
// （测试 max_abs=0）；与官方 as-run float32 的差异严格等于官方自身 fp32 噪声（测试单独量化）。

#include <torch/torch.h>

#include <cstdint>
#include <string>
#include <vector>

namespace rvc::train {

/// RVC 训练用 mel 参数（默认值 = 48k 官方 configs/v2/48k.json）。
struct MelParams {
    int64_t sample_rate = 48000;
    int64_t n_fft = 2048;
    int64_t hop_length = 480;  // = sample_rate / 100（官方 100 Hz 帧率）
    int64_t win_length = 2048;  // 官方 win_length == filter_length
    int64_t n_mels = 128;       // 32k=80 / 40k=125 / 48k=128
    double fmin = 0.0;
    double fmax = 0.0;  // <= 0 表示 sample_rate / 2
};

/// 与官方 RVC configs 对齐的训练用 mel 参数（数据集构建与训练损失共用，必须一致）：
///   32k -> n_fft=win=1024, hop=320,  n_mels=80  （configs/v1/32k.json、v2/32k.json）
///   40k -> n_fft=win=2048, hop=400,  n_mels=125 （configs/v1/40k.json）
///   48k -> n_fft=win=2048, hop=480,  n_mels=128 （configs/v1|v2/48k.json）
///   fmin=0、fmax=sr/2（官方 configs 的 mel_fmax=null，librosa 取 sr/2）。
/// 其它采样率没有官方 config，回落到 2048/2048/hop=sr/100/128（仅兜底，官方不支持）。
MelParams training_mel_params_for_sample_rate(int64_t sample_rate);

/// 官方 configs 的训练段长（**样本数**，train.segment_size）：
///   32k(v1/v2)=12800、40k(v1)=12800、48k v1=11520、48k v2=17280。
/// 训练循环里按 segment_size // hop_length 换算成 100 Hz mel 帧数
/// （40 / 32 / 24 / 36 帧）；不支持的采样率直接报错（官方只有 32k/40k/48k）。
/// version 取底模检查点 metadata 的 "version"（缺省按 "v2"，与 RVC 默认一致）。
int64_t training_segment_size_samples(int64_t sample_rate, const std::string& version);

/// 与 training_mel_params_for_sample_rate 相同的预设（保留旧名字给特征调试/测试用）。
MelParams mel_params_for_sample_rate(int64_t sample_rate);

/// 复刻 librosa.filters.mel(sr, n_fft, n_mels, fmin, fmax, htk=False, norm="slaney")：
/// Slaney mel 刻度 + slaney 面积归一化，返回 CPU float32 [n_mels, n_fft/2 + 1]。
/// fmax <= 0 时取 sample_rate / 2。
torch::Tensor mel_filterbank(int64_t sample_rate,
                             int64_t n_fft,
                             int64_t n_mels,
                             double fmin,
                             double fmax);

/// 对数 mel：audio [..., N]（float 任意维度、CPU/CUDA）→ [..., n_mels, frames]。
///
/// center=false（默认，官方训练口径 train/mel_processing.py::mel_spectrogram_torch）：
///   先 reflect pad 两侧各 (n_fft-hop)/2 → torch.stft(center=False, hann)
///   → 幅度 sqrt(real² + imag² + 2e-7)
///   → mel_filterbank（librosa htk=False/slaney）矩阵乘
///   → ln(clamp(x, min=2e-6))
///   帧数 = floor(N / hop)（与官方一致，比 center=True 少 1 帧且无半帧偏移）。
/// center=true 是历史调试口径（torch.stft center=True，不做手工 pad，帧数 = 1 + floor(N/hop)），
/// 与官方训练公式不同，只用于旧对拍/调试。
/// 内部用 float64 计算（见文件头说明），输出转回 audio.dtype()。
/// 可 autograd：对 audio 反向传播（mel.sum().backward()）。
torch::Tensor log_mel_spectrogram(const torch::Tensor& audio,
                                  const MelParams& params,
                                  bool center = false);

/// 上一条的显式参数版本（参数含义同上；fmax 取 sr/2，fmin=0）。
torch::Tensor log_mel_spectrogram(const torch::Tensor& audio,
                                  int64_t sample_rate,
                                  int64_t n_fft,
                                  int64_t hop_length,
                                  int64_t win_length,
                                  int64_t n_mels,
                                  bool center = false);

/// RVC 训练用的 coarse/fine pitch。
struct PitchPair {
    torch::Tensor coarse;  ///< [1, 1, T] kLong，1..255
    torch::Tensor fine;    ///< [1, 1, T] float32，Hz（清音帧已按 pipeline 线性插值）
};

/// f0(Hz) → RVC coarse/fine pitch（fmin=50、fmax=1100、255 bins，f0_up_key=0）。
///
/// 与 infer/vc/pipeline.py::get_f0 的转换一致：
///   1) f0 == 0 的清音帧用相邻 voiced 帧线性插值（全清音则不插值；与 np.interp 的端点钳制一致）；
///   2) f0_mel = 1127 * ln(1 + f0/700)，映射到 [1, 255] 后 np.rint（四舍六入五成双）得 coarse；
///   3) fine = 插值后的 f0（Hz）。
/// 返回 CPU 张量（trainer 自行 .to(device)）。
PitchPair pitch_from_f0(const std::vector<float>& f0_hz);

/// hubert 特征 [B, T, C] → [B, 2T, C]（F.interpolate(scale_factor=2, mode="nearest")，RVC 同款）。
/// 可 autograd。
torch::Tensor upsample_feats_2x(const torch::Tensor& feats);

/// 沿 dim 截断到 frames 帧（frames >= 当前帧数时原样返回）。可 autograd（narrow）。
torch::Tensor truncate_frames(const torch::Tensor& tensor, int64_t frames, int64_t dim = 1);

/// hubert 特征 [B, T, C]（50Hz）→ 2x 上采样到 100Hz 并截断到 spec 帧数。
/// 对应 pipeline：feats = F.interpolate(feats.permute(0,2,1), scale_factor=2).permute(0,2,1)[:, :p_len]。
torch::Tensor align_feats_to_spec(const torch::Tensor& feats, int64_t spec_frames);

}  // namespace rvc::train
