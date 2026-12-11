module;
#include <torch/types.h>

module gsv.reference_audio;
import std;
import voc.audio.resample.tensor;
import gsv.acoustic;
import gsv.core;
import gsv.model.api;
import gsv.time;
import gsv.utf8.paths;

extern "C++" {
namespace gsv::pipeline {
using torch::Tensor;

namespace {
Tensor normalize_wave(const Tensor& wav, const char* name) {
    Tensor result = wav.to(torch::kFloat32).contiguous();
    if (result.dim() == 1) {
        result = result.unsqueeze(0);
    }
    if (result.dim() != 2 || result.size(0) != 1) {
        throw std::runtime_error(std::string(name) + " 期望 [1,N]，实际 " + gsv::model::shape_string(result));
    }
    return result;
}

}

torch::Tensor load_decoder_mono(const std::filesystem::path& path, int rate) {
    auto audio=core::decode_audio_channels(path);
    if (audio.samples.empty()) return torch::empty({0},torch::kFloat);
    return voc::audio::resample_decoder_mono(voc::audio::mix_decoded_channels(audio.samples, audio.channels, audio.channel_mask, false).flatten(),audio.sample_rate,rate);
}

Tensor normalize_codes_1d(const Tensor& codes) {
    Tensor result = codes.to(torch::kLong).contiguous();
    if (result.dim() == 1) {
        return result;
    }
    if (result.dim() == 2 && result.size(0) == 1) {
        return result[0];
    }
    if (result.dim() == 3 && result.size(0) == 1 && result.size(1) == 1) {
        return result[0][0];
    }
    throw std::runtime_error("语义 token 形状不支持: " + gsv::model::shape_string(result));
}

torch::Tensor load_wav_1n(const std::filesystem::path& path, std::int64_t* sample_rate, const char* what) {
    core::WavAudio audio = core::read_wav(path);
    std::vector<float> mono = core::mix_to_mono(audio);
    std::int64_t frames = static_cast<std::int64_t>(mono.size());
    auto tensor = torch::from_blob(mono.data(), {1, frames}, torch::TensorOptions().dtype(torch::kFloat32)).clone();
    *sample_rate = audio.sample_rate;
    gsv::log::info("读取 {}: {} @ {} Hz, {:.2f} s", what, gsv::utf8::to_utf8(path), audio.sample_rate,
                   static_cast<double>(frames) / audio.sample_rate);
    return tensor;
}

Tensor extract_reference_mel(model::ScriptModule& refprep, const Tensor& ref32k) {
    const auto input = normalize_wave(ref32k, "ref32k").to(refprep.device(), refprep.dtype());
    const auto features = refprep.forward_multi({input});
    if (features.size() != 2) throw std::runtime_error("refprep 需要返回 ge 和 mel2");
    auto mel = features[1].to(torch::kCPU, torch::kFloat32);
    require_mel_shape(mel, "refprep.mel2");
    return mel;
}


ReferenceAudioFeatures extract_reference_audio(model::ScriptModule& ssl, model::ScriptModule& vq,
    model::ScriptModule& refprep, const torch::Device& encoder_device, bool refprep_on_gpu,
    const Tensor& ref16k, const Tensor& ref32k, std::int64_t ssl_silence_samples) {
    core::Stopwatch timer;
    ReferenceAudioFeatures cache;
    const Tensor wav16k = normalize_wave(ref16k, "ref16k");
    // ---- 官方参考音 3~10 秒校验（TTS.py:907-918 _set_prompt_semantic）----
    //   if wav16k.shape[-1] > 160000 or wav16k.shape[-1] < 48000:
    //       raise OSError("参考音频在3~10秒范围外，请更换！")
    validate_reference_length(wav16k.size(1));
    const Tensor silence = torch::zeros({1, ssl_silence_samples}, wav16k.options());
    const Tensor wav_in = torch::cat({wav16k, silence}, -1);
    gsv::log::info("[ref] ssl 输入 = {}（末尾补 {} 个零，TTS.py:908 quirk）", gsv::model::shape_string(wav_in),
                   ssl_silence_samples);
    const auto ssl_dtype = ssl.dtype() == torch::kHalf ? torch::kHalf : torch::kFloat32;
    cache.ssl = ssl.forward({wav_in.to(encoder_device, ssl_dtype)});
    gsv::log::info("[ref] ssl = {}  ({:.2f} s)", gsv::model::shape_string(cache.ssl), timer.restart());

    const auto vq_dtype = vq.dtype() == torch::kHalf ? torch::kHalf : torch::kFloat32;
    cache.codes = normalize_codes_1d(vq.forward({cache.ssl.to(vq_dtype)}));
    gsv::log::info("[ref] codes = {}  ({:.2f} s)", gsv::model::shape_string(cache.codes), timer.restart());

    // ---- 官方参考音 32k 双口径（TTS.py:870-905 + 1797-1808）----
    //   ge（ref_enc 频谱路径）: 参考音峰值>1 时先除以 min(2, maxx)（TTS.py:886-888 _get_ref_spec）
    //   mel2（v5 CFM 的 prompt mel）: 官方用 prompt_cache["raw_audio"] 重采样到 32k 后**不归一化**
    //     （TTS.py:1797-1808：ref_audio = raw_audio -> resample -> mel_fn_v4 -> norm_spec）
    // 两者的共同点：16k(SSL) 路径官方都不归一化。refprep.pt 一次前向同时输出 ge/mel2，
    // 因此峰值>1 时需要调用两次（归一化输入取 ge，原始输入取 mel2）；峰值<=1 时只调用一次。
    // refprep：默认 CPU fp32；CUDA 会话 + refprep_gpu.pt 时模块在 GPU fp32。
    // 输入按模块 device/dtype 搬；ge 回 encp 设备，mel2 回 CPU（分块规划用）。
    const torch::Device refprep_device = refprep.device();
    const torch::ScalarType refprep_dtype = refprep.dtype();
    const auto refprep_input = [&](const Tensor& value) {
        return value.to(refprep_device).to(refprep_dtype);
    };
    Tensor ref32k_raw = normalize_wave(ref32k, "ref32k");
    const double ref32k_peak = ref32k_raw.abs().max().item<double>();
    Tensor ref32k_norm = ref32k_raw;
    double ref32k_divisor = 1.0;
    if (ref32k_peak > 1.0) {
        ref32k_divisor = std::min(2.0, ref32k_peak);
        ref32k_norm = ref32k_raw / ref32k_divisor;
        gsv::log::info("[ref] 32k 参考音峰值 {:.4f} > 1：ge 路径除以 min(2, maxx) = {:.4f}（官方 TTS.py:886-888）；"
                       "mel2 路径按官方用未归一化音频（TTS.py:1797-1808）",
                       ref32k_peak, ref32k_divisor);
    }
    const core::Stopwatch refprep_timer;
    std::vector<Tensor> result = refprep.forward_multi({refprep_input(ref32k_norm)});
    gsv::log::info("[ref] refprep({}) 耗时 {:.3f}s", refprep_on_gpu ? "cuda" : "cpu", refprep_timer.elapsed());
    if (result.size() != 2) {
        throw std::runtime_error("refprep 期望返回 (ge, mel2) 两个张量，实际 " + std::to_string(result.size()));
    }
    cache.ge = result[0].to(encoder_device);
    cache.mel2 = result[1].to(torch::kFloat32).to(torch::kCPU);  // 保持 CPU（分块规划/切片用）
    if (ref32k_divisor != 1.0) {
        cache.mel2 = extract_reference_mel(refprep, ref32k_raw);
    }
    require_mel_shape(cache.mel2, "refprep.mel2");
    gsv::log::info("[ref] ge = {} mel2 = {}  ({:.2f} s)", gsv::model::shape_string(cache.ge),
                   gsv::model::shape_string(cache.mel2), timer.restart());

    return cache;
}
}
}
