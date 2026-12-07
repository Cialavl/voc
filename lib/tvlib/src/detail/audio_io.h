#pragma once
// 音频输出：WAV 写出与尾部静音裁剪（24 kHz 单声道 PCM16）。
#include <cstdint>
#include <string>

namespace tvlib::detail::audio {

inline constexpr int kSampleRate = 24000;   // 模型输出采样率（VAE hop = 2048）

// 裁掉尾部静音：按 10ms 帧 RMS 找到最后一个有声帧，保留 300ms 余量。
// 返回有效采样数（<= count）。
std::int64_t trim_tail(const float* samples, std::int64_t count, int sample_rate);

// 写 16-bit 单声道 WAV；路径为 UTF-8，内部走宽字符文件 API。
void write_wav(const std::string& path, const float* samples, std::int64_t count, int sample_rate);

} // namespace tvlib::detail::audio
