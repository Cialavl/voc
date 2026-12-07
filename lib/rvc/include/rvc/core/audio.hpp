#pragma once

#include <torch/torch.h>

#include <expected>
#include <filesystem>
#include <string>
#include <vector>

namespace rvc::core {

/// 单声道音频（float32，范围约 [-1, 1]）。
struct Audio {
    int sample_rate = 0;
    torch::Tensor samples;  // [N] float32, CPU
};

/// 读 WAV（PCM 16/24/32-bit、IEEE float 32/64、WAVE_FORMAT_EXTENSIBLE），多声道平均成单声道。
std::expected<Audio, std::string> load_wav(const std::filesystem::path& path);

/// 读任意受支持的音频输入（单声道 float32、保持源采样率）：
///   - `.wav` / `.wave`（大小写不敏感）：**完全走 load_wav**，行为/数值与以前逐位一致；
///   - 其它扩展名（mp3/flac/m4a/aac/wma 等）：Windows Media Foundation 解码
///     （动态加载 mfplat/mfreadwrite，不新增链接依赖；见 src/core/audio_decode.cpp）。
/// 失败返回可读错误（路径 + 原因 + 处理建议）。WAV 路径不依赖 Media Foundation。
std::expected<Audio, std::string> load_audio(const std::filesystem::path& path);

/// 保留声道的音频输入，samples 为 [channels, frames]。
std::expected<Audio, std::string> load_wav_channels(const std::filesystem::path& path);
std::expected<Audio, std::string> load_audio_channels(const std::filesystem::path& path);

/// 该路径是否按 WAV 解码（扩展名 .wav / .wave，大小写不敏感）。
bool is_wav_input(const std::filesystem::path& path);

/// Media Foundation 运行库是否可用（WAV 解码不需要；用于日志/诊断/测试）。
bool media_foundation_available();

/// 写 16-bit PCM WAV（单声道）。样本量化口径与官方 Python 推理一致
/// （见 pcm16_quantize_like_python），不再做 clamp+lround。
std::expected<void, std::string> save_wav_pcm16(const std::filesystem::path& path,
                                                const torch::Tensor& samples,
                                                int sample_rate);

/// 官方推理输入峰值归一化（infer/vc/modules.py:243-245 vc_single）：
/// peak = max(|x|) / ceiling，peak > 1 时整体除以 peak（即峰值压到 ceiling）；
/// 否则原样返回（不做提升）。输入输出都是 float32。
torch::Tensor normalize_input_peak(const torch::Tensor& samples, double ceiling = 0.95);

/// 官方推理输出量化（infer/vc/pipeline.py:402-406）：
/// peak 超过 0.99 时整体缩放，使最大值恰为 0.99；再 ×32768（缩放后整数倍更小）
/// 并向零截断成 int16。返回 [N] int16（CPU），用于 WAV 落盘与对拍。
torch::Tensor pcm16_quantize_like_python(const torch::Tensor& samples);

/// 高质量窗口 sinc 重采样（Blackman 窗，半径 16）。不追求与 soxr 逐位一致，
/// 用于 CLI 的输入输出采样率变换；对齐测试用 16 kHz 数据不经过这里。
std::expected<Audio, std::string> resample(const Audio& audio, int target_sample_rate);

/// 官方离线变声入口的 16 kHz 解码滤波器，包括首尾镜像与刷新长度。
std::expected<Audio, std::string> resample_inference_input(const Audio& audio);

/// RVC 预处理里的高通：5 阶 Butterworth 48 Hz @16 kHz + scipy 同款 filtfilt（零相位）。
/// 系数与 filtfilt 行为按 scipy.signal.butter(N=5, Wn=48, fs=16000) 固定内嵌。
torch::Tensor highpass_48hz(const torch::Tensor& samples);

std::vector<float> to_vector(const torch::Tensor& tensor);
torch::Tensor from_vector(const std::vector<float>& values, int64_t device_index_unused = 0);

}  // namespace rvc::core
