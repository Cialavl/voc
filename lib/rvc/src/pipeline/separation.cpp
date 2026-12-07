#include "rvc/pipeline/separation.hpp"

#include "rvc/core/audio.hpp"
#include "rvc/core/output_path.hpp"
#include "rvc/io/audio_encoder.hpp"
#include "rvc/io/pymss_m4a.hpp"
#include "rvc/models/dml/roformer.hpp"
#include "rvc/models/separation_model.hpp"

#include <algorithm>
#include <array>
#include <filesystem>
#include <format>
#include <set>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace rvc::pipeline {
namespace {

namespace fs = std::filesystem;
namespace io = rvc::io;

constexpr std::array presets{
    SeparationPreset{"dereverb-less-aggressive-18.8050", "dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt",
           "dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.yaml", "noreverb", "reverb", 1, 176400, "mel_band_roformer"},
    SeparationPreset{"dereverb-anvuew-19.1729", "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt",
           "dereverb_mel_band_roformer_anvuew_sdr_19.1729.yaml", "noreverb", "reverb", 1, 176400, "mel_band_roformer"},
    SeparationPreset{"vocals-bs-roformer-368", "model_bs_roformer_ep_368_sdr_12.9628.ckpt",
           "model_bs_roformer_ep_368_sdr_12.9628.yaml", "vocals", "instrumental", 1, 264600, "bs_roformer"},
    SeparationPreset{"vocals-bs-roformer-317", "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
           "model_bs_roformer_ep_317_sdr_12.9755.yaml", "vocals", "instrumental", 4, 176400, "bs_roformer"},
    SeparationPreset{"karaoke-mel-roformer-10.1956", "model_mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt",
           "config_mel_band_roformer_karaoke.yaml", "main_vocal", "off_vocal", 1, 264600, "mel_band_roformer"}};

std::string utf8(const fs::path& path) {
    const auto bytes = path.u8string();
    return {reinterpret_cast<const char*>(bytes.data()), bytes.size()};
}

fs::path path_from(std::string_view value) {
    return fs::path(std::u8string(reinterpret_cast<const char8_t*>(value.data()), value.size()));
}

torch::Tensor load(const fs::path& file, int sample_rate) {
    auto loaded = rvc::core::load_audio_channels(file);
    if (!loaded) throw std::runtime_error(loaded.error());
    if (loaded->samples.size(0) < 1 || loaded->samples.size(0) > 2 || loaded->samples.size(1) == 0 ||
        !torch::isfinite(loaded->samples).all().item<bool>()) {
        throw std::invalid_argument("PyMSS 需要有限值的单声道或双声道音频");
    }
    std::vector<torch::Tensor> channels;
    for (const auto& source : loaded->samples.unbind(0)) {
        auto transformed = rvc::core::resample({loaded->sample_rate, source}, sample_rate);
        if (!transformed) throw std::runtime_error(transformed.error());
        channels.push_back(std::move(transformed->samples));
    }
    if (channels.size() == 1) channels.push_back(channels.front());
    return torch::stack(channels);
}

void write(const fs::path& path, const torch::Tensor& stereo, int rate, io::AudioFormat format, int bitrate,
           int wav_bits, int flac_bits) {
    if (!torch::isfinite(stereo).all().item<bool>()) throw std::runtime_error("PyMSS 音轨含非有限值");
    const auto channels = static_cast<int>(stereo.size(0));
    const auto interleaved = stereo.transpose(0, 1).contiguous();
    if (format == io::AudioFormat::M4a && io::write_pymss_m4a(path, interleaved, rate, bitrate)) return;
    if (format == io::AudioFormat::Wav) {
        const auto written = wav_bits == 32 ? io::write_float_wave_file(path, interleaved, rate, channels)
                                            : io::write_pcm_wave_file(path, interleaved, rate, channels, wav_bits);
        if (!written) throw std::runtime_error(written.error());
        return;
    }
    if (format == io::AudioFormat::Flac && flac_bits == 24) {
        const auto pcm = (interleaved * 8388608.0).round().clamp(-8388608, 8388607).to(torch::kInt32);
        const auto written = io::encode_flac_pcm24_file(path,
            {pcm.data_ptr<std::int32_t>(), static_cast<std::size_t>(pcm.numel())}, rate, channels);
        if (!written) throw std::runtime_error(written.error());
        return;
    }
    const auto pcm = (interleaved * 32768.0).floor().clamp(-32768, 32767).to(torch::kInt16);
    const auto written = io::encode_pcm16_file(path, {pcm.data_ptr<std::int16_t>(), static_cast<std::size_t>(pcm.numel())},
                                               rate, channels, format, bitrate);
    if (!written) throw std::runtime_error(written.error());
}

} // namespace

std::span<const SeparationPreset> separation_presets() { return presets; }

SeparationResult separate_audio(const SeparationRequest& request, std::stop_token stop,
    const std::function<void(SeparationProgress)>& progress) {
    auto [input, output, primary, secondary, weights, config, models, device, preset_id, format,
          bitrate, overlap, batch, files, tta, save_as_folder, wav_bits, flac_bits,
          chunk_samples, standardize, normalize_outputs, legacy, vr, stem_batch_size, mask_mode, cuda_attention_backend, cuda_device_ids, model_dtype, pymss_config] = request;
    const SeparationPreset* preset = nullptr;
    if (!preset_id.empty()) {
        const auto found = std::ranges::find(presets, preset_id, &SeparationPreset::id);
        if (found == presets.end()) throw std::invalid_argument("未知 PyMSS 预设: " + preset_id);
        preset = &*found;
        if (weights.empty()) weights = models / path_from(preset->weights);
        if (config.empty()) {
            config = models / path_from(preset->config);
            if (!fs::is_regular_file(config) && preset->id.starts_with("dereverb-")) {
                const auto shared = models / "dereverb_mel_band_roformer_anvuew.yaml";
                if (fs::is_regular_file(shared)) config = shared;
            }
        }
    }
    if (primary.empty()) primary = output;
    if (secondary.empty()) secondary = output;
    if ((input.empty() && files.empty()) || weights.empty() || primary.empty() || secondary.empty()) {
        throw std::invalid_argument("需要输入、权重和两个输出目录");
    }
    if (bitrate < 32 || bitrate > (format == io::AudioFormat::M4a ? 1024 : 320) ||
        overlap < -1 || overlap > 2'000'000 || batch < 0 || batch > 32) {
        throw std::invalid_argument("PyMSS 码率、重叠长度或批大小超出范围");
    }
    if ((wav_bits != 16 && wav_bits != 24 && wav_bits != 32) || (flac_bits != 16 && flac_bits != 24))
        throw std::invalid_argument("PyMSS 音轨位深无效");
    const auto extension = weights.extension();
    if (config.empty() && extension != ".th" && extension != ".yaml" && extension != ".yml") {
        auto sidecar = weights;
        sidecar.replace_extension(".yaml");
        if (!fs::is_regular_file(sidecar)) sidecar.replace_extension(".yml");
        if (fs::is_regular_file(sidecar)) config = sidecar;
    }
    rvc::models::RoformerOptions inference{overlap != -1 ? overlap : (preset ? preset->overlap : -1),
        batch ? batch : (preset ? preset->batch : 0), tta};
    inference.chunk_samples = chunk_samples;
    inference.standardize = standardize;
    inference.normalize_outputs = normalize_outputs;
    inference.legacy = legacy;
    inference.vr = vr;
    inference.stem_batch_size = stem_batch_size;
    inference.mask_mode = mask_mode;
    inference.cuda_attention_backend = cuda_attention_backend;
    inference.cuda_device_ids = cuda_device_ids;
    inference.model_dtype = model_dtype;
    inference.pymss_config = pymss_config;
    const auto target = [&] {
        try {
            return rvc::models::roformer_device(device, inference);
        } catch (const c10::Error&) {
            throw std::invalid_argument("PyMSS 需要可用的 CPU、CUDA 或 DirectML 设备");
        }
    }();
    if (!target.is_cpu() && !target.is_cuda()) {
        throw std::invalid_argument("PyMSS 需要可用的 CPU、CUDA 或 DirectML 设备");
    }
    if (target.is_cuda() && (!torch::cuda::is_available() ||
        (target.has_index() && target.index() >= torch::cuda::device_count()) ||
        std::ranges::any_of(cuda_device_ids, [](int id) { return id < 0 || id >= torch::cuda::device_count(); }))) {
        throw std::invalid_argument("指定的 PyMSS CUDA 设备不可用");
    }
    const bool explicit_files = !files.empty();
    if (explicit_files) {
        if (!input.empty()) throw std::invalid_argument("PyMSS 输入文件列表与输入路径只能选择一种");
        std::ranges::sort(files);
        files.erase(std::unique(files.begin(), files.end()), files.end());
    } else if (fs::is_regular_file(input)) files.push_back(input);
    else if (fs::is_directory(input)) {
        for (const auto& file : fs::directory_iterator(input)) if (file.is_regular_file()) files.push_back(file.path());
        std::ranges::sort(files);
    } else throw std::invalid_argument("输入路径无效");
    SeparationResult result{.total = files.size()};
    if (stop.stop_requested()) {
        result.cancelled = true;
        return result;
    }
    if (files.empty()) throw std::invalid_argument("没有找到可处理的音频文件");
    if (progress) progress({0, result.total, "正在加载模型"});
    fs::create_directories(primary);
    fs::create_directories(secondary);
    const torch::InferenceMode guard;
    const rvc::models::SeparationModel engine(weights, config, target, inference);
    std::set<fs::path, rvc::core::OutputPathLess> used_stems;
    for (const auto& file : files) {
        if (stop.stop_requested()) break;
        SeparationProgress event{result.completed + result.failed, result.total,
                                 std::format("正在分离 {}", utf8(file.filename()))};
        if (progress) progress(event);
        try {
            const auto tracks = engine.separate(load(file, engine.sample_rate()), stop, [&](float fraction) {
                if (progress) progress({event.processed, event.total, {}, false, fraction});
            });
            if (stop.stop_requested()) break;
            auto stem = utf8(file.stem());
            if (explicit_files || files.size() > 1) {
                const auto base = stem;
                for (int number = 2; !used_stems.insert(path_from(stem)).second; ++number) {
                    stem = std::format("{}_{}", base, number);
                }
            }
            for (std::size_t j = 0; j < tracks.size(); ++j) {
                const auto suffix = (preset && tracks.size() == 2)
                    ? (j == 0 ? preset->primary_suffix : preset->residual_suffix) : std::string_view(tracks[j].name);
                const auto name = std::format("{}_{}.{}", stem, suffix, io::audio_format_name(format));
                auto folder = j == 0 ? primary : secondary;
                if (save_as_folder) {
                    folder /= path_from(stem);
                    fs::create_directories(folder);
                }
                const auto path = folder / path_from(name);
                if (fs::exists(path) && fs::equivalent(file, path)) throw std::invalid_argument("输入与输出文件相同");
                write(path, tracks[j].audio, engine.sample_rate(), format, bitrate, wav_bits, flac_bits);
            }
            ++result.completed;
            event.message = std::format("已分离 {}", utf8(file.filename()));
        } catch (const std::exception& error) {
            ++result.failed;
            event.message = std::format("{}: {}", utf8(file), error.what());
            event.error = true;
        }
        event.processed = result.completed + result.failed;
        if (progress) progress(std::move(event));
    }
    result.cancelled = stop.stop_requested() && result.completed + result.failed < result.total;
    return result;
}

} // namespace rvc::pipeline
