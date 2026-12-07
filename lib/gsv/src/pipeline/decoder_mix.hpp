#pragma once
#include "core/audio_decode.hpp"
#include "rvc/core/decoder_resample.hpp"
#include <array>
#include <bit>
#include <numbers>

namespace gsv::pipeline {
// Default FFmpeg channel layouts for unlabelled input with one to eight channels.
inline torch::Tensor decoder_mix(core::DecodedAudio& audio, bool stereo) {
    constexpr std::array<unsigned,9> layouts{0,4,3,11,263,55,63,1807,1599};
    if (audio.channels <= 0 || audio.samples.size() % audio.channels != 0)
        throw std::invalid_argument("解码音频声道无效");
    auto mask = audio.channel_mask;
    if (!mask && audio.channels < static_cast<int>(layouts.size())) mask = layouts[audio.channels];
    const auto input = torch::from_blob(audio.samples.data(),{static_cast<int64_t>(audio.samples.size()/audio.channels),audio.channels},torch::kFloat);
    if (std::popcount(mask) != audio.channels || (mask & ~0x73fu) || (mask != 4 && (mask & 3) != 3)) {
        // Keep accepting unlabelled microphone arrays in the mono training and slicing paths.
        if (!stereo) return input.mean(1, true).t().contiguous();
        throw std::invalid_argument("无法确定多声道音频的扬声器布局");
    }
    constexpr float side = 1.f / std::numbers::sqrt2_v<float>;
    if (mask == 4) return stereo ? input.t().repeat({2,1})*side : input.t().clone();
    if (mask == 3) return stereo ? input.t().clone(torch::MemoryFormat::Contiguous) : input.mean(1,true).t()*std::numbers::sqrt2_v<float>;
    // FFmpeg retains floating-point headroom for mono. For an integer stereo
    // destination it scales the matrix by the largest absolute row sum.
    std::vector<float> coefficients;
    float left_sum = 0, right_sum = 0;
    for (unsigned pos=1; pos<=1024; pos<<=1) {
        if (!(mask & pos)) continue;
        float left=0, right=0, mono=0;
        switch (pos) {
        case 1: left=1; mono=side; break;
        case 2: right=1; mono=side; break;
        case 4: left=right=side; mono=1; break;
        case 8: break; // low-frequency effects
        case 16: case 512: left=side; mono=0.5f; break;
        case 32: case 1024: right=side; mono=0.5f; break;
        case 256: left=right=mono=0.5f; break;
        }
        left_sum+=left; right_sum+=right;
        if (stereo) { coefficients.push_back(left); coefficients.push_back(right); }
        else coefficients.push_back(mono);
    }
    auto matrix=torch::tensor(coefficients).reshape({audio.channels,stereo ? 2 : 1});
    if (stereo) matrix.div_(std::max({1.f,left_sum,right_sum}));
    return torch::mm(input,matrix).t().contiguous();
}

inline torch::Tensor load_decoder_mono(const std::filesystem::path& path, int rate) {
    auto audio=core::decode_audio_channels(path);
    if (audio.samples.empty()) return torch::empty({0},torch::kFloat);
    return rvc::core::resample_decoder_mono(decoder_mix(audio,false).flatten(),audio.sample_rate,rate);
}
}
