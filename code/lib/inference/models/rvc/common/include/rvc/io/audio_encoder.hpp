#pragma once
// RVC 输出音频格式（官方 infer/cli.py --format wav/flac/mp3/m4a 的 C++ 等价）。
//
// WAV：纯 C++ 写出 16-bit PCM / 24-bit PCM / 32-bit float；
// FLAC / MP3 / M4A：Windows Media Foundation（SinkWriter）转码，**不新增链接依赖**
// （mfplat.dll/mfreadwrite.dll 动态加载，GUID 本地 constexpr 定义，接口只走虚表）。
#include <filesystem>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <torch/torch.h>

namespace rvc::io {

enum class AudioFormat { Wav, Flac, Mp3, M4a };

/// "wav"/"flac"/"mp3"/"m4a"（大小写不敏感）；未知返回 nullopt。
std::optional<AudioFormat> parse_audio_format(std::string_view text);

/// 小写扩展名（wav/flac/mp3/m4a）。
std::string_view audio_format_name(AudioFormat format);

struct AudioWriteOptions {
    AudioFormat format = AudioFormat::Wav;
    /// WAV 位深：16（PCM，默认，口径与 core::save_wav_pcm16 一致）/ 24（PCM）/ 32（IEEE float）。
    int wav_bits = 16;
    /// MP3/M4A 目标码率（kbps）；FLAC 忽略。默认 192。
    int bitrate_kbps = 192;
};

/// 写单声道音频（samples 为任意 shape 的 float 张量，CPU/GPU 均可）。
///   16-bit PCM：完全复用 core::save_wav_pcm16 的「peak/0.99 缩放 + 向零截断」量化口径；
///   24-bit PCM：同口径 × 2^23；32-bit float：原始 float32（不缩放，避免精度损失）；
///   FLAC：16-bit PCM 输入（无损，解码与 WAV16 逐位一致）；MP3/M4A：16-bit PCM 输入（有损）。
std::expected<void, std::string> write_audio_file(const std::filesystem::path& path,
                                                  const torch::Tensor& samples,
                                                  int sample_rate,
                                                  const AudioWriteOptions& options);

/// 编码已量化的交织 PCM16。保留输入声道与整数值，支持 FLAC、MP3 和 M4A。
std::expected<void, std::string> encode_pcm16_file(const std::filesystem::path& path,
                                                  std::span<const std::int16_t> pcm,
                                                  int sample_rate, int channels,
                                                  AudioFormat format, int bitrate_kbps);

/// Encode interleaved signed 24-bit samples held in int32 containers.
std::expected<void, std::string> encode_flac_pcm24_file(const std::filesystem::path& path,
    std::span<const std::int32_t> pcm, int sample_rate, int channels);

std::expected<void, std::string> write_float_wave_file(const std::filesystem::path& path,
                                                      const torch::Tensor& interleaved,
                                                      int sample_rate, int channels);

std::expected<void, std::string> write_pcm_wave_file(const std::filesystem::path& path,
    const torch::Tensor& interleaved, int sample_rate, int channels, int bits);

/// Media Foundation 编码能力探测：对 flac/mp3/m4a 各试写 0.05s 静音，返回成功格式列表
/// （按失败原因另附 `probe_media_foundation_encoders()` 的明细）。
struct FormatProbeResult {
    std::string format;
    bool available = false;
    std::string detail;
};
std::vector<FormatProbeResult> probe_media_foundation_encoders();

}  // namespace rvc::io
