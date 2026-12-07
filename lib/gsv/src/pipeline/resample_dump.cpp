#include "pipeline/resample_dump.hpp"

#include <torch/torch.h>

#include <vector>

#include "core/audio_decode.hpp"
#include "core/log.hpp"
#include "core/utf8.hpp"
#include "core/wav.hpp"
#include "pipeline/audio_resample.hpp"

namespace gsv::pipeline {

int run_resample_dump(const std::filesystem::path& in_wav, std::int64_t target_sr,
                      const std::filesystem::path& out_wav) {
    // WAV 走原 read_wav（行为不变）；mp3/flac/m4a 等走 Media Foundation 解码
    std::int64_t input_sr = 0;
    std::vector<float> mono;
    if (core::is_wav_path(in_wav)) {
        core::WavAudio audio = core::read_wav(in_wav);
        input_sr = audio.sample_rate;
        mono = core::mix_to_mono(audio);
    } else {
        mono = core::decode_audio_mono(in_wav, &input_sr);
    }
    auto tensor = torch::from_blob(mono.data(), {1, static_cast<std::int64_t>(mono.size())},
                                   torch::TensorOptions().dtype(torch::kFloat32)).clone();
    // 口径：16k 参考音与官方 TTS.py:907-918 的 match_librosa=True 对齐（resampy kaiser_best）；
    // 其它目标采样率沿用 torchaudio 口径（官方 32k 路径就是它）。
    auto resampled = (target_sr == 16000 ? resample_reference_16k(tensor, input_sr)
                                        : resample_torchaudio(tensor, input_sr, target_sr))
                         .contiguous();
    std::vector<float> samples(resampled.data_ptr<float>(), resampled.data_ptr<float>() + resampled.numel());
    core::WavSpec spec;
    spec.sample_rate = static_cast<int>(target_sr);
    spec.channels = 1;
    const std::string name = gsv::utf8::to_utf8(out_wav);
    const bool float_output = name.size() >= 8 && name.compare(name.size() - 8, 8, ".f32.wav") == 0;
    if (float_output) {
        core::write_wav_float32(out_wav, samples, samples.size(), spec);
    } else {
        core::write_wav_pcm16(out_wav, samples, samples.size(), spec);
    }
    const char* mode = "torchaudio";
    if (target_sr == 16000) {
        mode = resampy_kaiser_best_available() ? "resampy kaiser_best" : "torchaudio（resampy 表缺失，回退）";
    }
    gsv::log::info("resampled {} {}Hz -> {} {}Hz, {} frames -> {}（口径={}）", gsv::utf8::to_utf8(in_wav),
                   input_sr, gsv::utf8::to_utf8(out_wav), target_sr, mono.size(), samples.size(), mode);
    return 0;
}

}  // namespace gsv::pipeline
