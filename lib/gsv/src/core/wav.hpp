// ============================================================================
// gsv_cpp —— src/core/wav.hpp
//
// 最小 WAV 写出（RIFF / PCM16，单/双声道，不引入第三方依赖）。
// 数值转换刻意对齐 Python 参考实现：
//   torchaudio / numpy 侧是 (x * 32768).clamp(-32768, 32767).astype(int16)
//   C++ 侧用 double 乘法后 static_cast<int16_t>（C++ 的 float->int 也是向零截断，
//   与 numpy astype 一致），因此同一 float 波形写出的 PCM 与 Python 逐样本相同。
// ============================================================================
#pragma once
#include "core/pcm16.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace gsv::core {

struct WavSpec {
    int sample_rate = 48000;  // v5 vocoder 输出 48 kHz
    int channels = 1;         // mono
    Pcm16Conversion conversion = Pcm16Conversion::Saturate;
};

// samples 为交织排列的 float 波形（范围约定 [-1, 1]，超出直接 clamp），
// frames 为每声道的采样点数（总样本数 = frames * channels）。
void write_wav_pcm16(const std::filesystem::path& path, std::span<const float> samples, std::size_t frames,
                     const WavSpec& spec);

// 写出 IEEE float32 WAV（不做 clamp/量化；对拍/测试用：保留重采样/归一化的完整精度）。
// WAVE_FORMAT_IEEE_FLOAT、32 bit、与 numpy soundfile subtype="FLOAT" / torchaudio .float() 等价。
void write_wav_float32(const std::filesystem::path& path, std::span<const float> samples, std::size_t frames,
                       const WavSpec& spec);

// ---- 读取（本工程推理入口用；支持 PCM 8/16/24/32 与 IEEE float 32/64，
//      WAVE_FORMAT_EXTENSIBLE 亦可；多声道按原样保存交织样本，调用方可自行降混）----
struct WavAudio {
    int sample_rate = 0;
    int channels = 0;
    int bits_per_sample = 0;
    int format = 0;  // 1=PCM, 3=IEEE float
    std::size_t frames = 0;
    std::vector<float> samples;  // 交织，[-1,1] 归一化
    std::uint32_t channel_mask = 0;
};

WavAudio read_wav(const std::filesystem::path& path);

// 多声道降混为单声道（算术平均，与 torchaudio/py 一致）
std::vector<float> mix_to_mono(const WavAudio& audio);

}  // namespace gsv::core
