#include "lib/inference/models/frcrn/speech_frcrn_ans_cirm_16k/denoise.hpp"
#include "lib/inference/models/detail/audio_batch.hpp"

#include "core/audio_decode.hpp"
#include "core/log.hpp"
#include "core/utf8.hpp"
#include "core/wav.hpp"
#include "model/torch_env.hpp"
#include "pipeline/audio_resample.hpp"
#include "rvc/io/checkpoint.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <format>
#include <print>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace gsv::train {
namespace {

namespace fs = std::filesystem;
using torch::Tensor;
constexpr std::int64_t kRate = 16000;
constexpr std::int64_t kStride = 12000;
constexpr int kUnetDepth = 7;

// Inference for the released speech_frcrn_ans_cirm_16k checkpoint (depth 14).
class Frcrn {
public:
    Frcrn(const fs::path& checkpoint, const torch::Device& device) : device_(device) {
        const auto loaded = rvc::io::load_checkpoint_value(checkpoint);
        if (!loaded) throw std::runtime_error(loaded.error());
        if (!loaded->is_dict()) throw std::runtime_error("FRCRN checkpoint requires a tensor dictionary");
        for (const auto& [key, value] : loaded->as_dict()) {
            if (key.is_string() && value.is_tensor() && value.as_tensor().is_floating_point()) {
                weights_.emplace(key.as_string(), value.as_tensor().to(device_, torch::kFloat32));
            }
        }
        if (!weight("stft.weight").sizes().equals({642, 1, 640}) ||
            !weight("istft.weight").sizes().equals({642, 1, 640})) {
            throw std::runtime_error("Unsupported FRCRN STFT geometry");
        }
    }

    Tensor enhance(const Tensor& wave, std::stop_token stop) const {
        const auto count = wave.size(1);
        // Keep the padding and first/last window behavior of ModelScope ANSPipeline.
        auto padded = count;
        if (count < kRate) {
            padded = kRate;
        } else if (count < kRate + kStride) {
            padded = kRate + kStride;
        } else if ((count - kRate) % kStride != 0) {
            padded += count - ((count - kRate) / kStride) * kStride;
        }
        const auto audio = torch::constant_pad_nd(wave, {0, padded - count}, 0).to(device_);
        if (count <= 120 * kRate) return forward(audio).slice(1, 0, count).to(torch::kCPU);

        constexpr auto margin = (kRate - kStride) / 2;
        auto output = torch::zeros({1, padded}, torch::kFloat32);
        for (std::int64_t start = 0; start + kRate <= padded; start += kStride) {
            detail::check_audio_batch_stop(stop);
            const auto begin = start == 0 ? 0 : margin;
            const auto window = forward(audio.slice(1, start, start + kRate));
            output.slice(1, start + begin, start + kRate - margin)
                .copy_(window.slice(1, begin, kRate - margin));
        }
        return output.slice(1, 0, count);
    }

private:
    const Tensor& weight(const std::string& key) const {
        const auto item = weights_.find(key);
        if (item == weights_.end()) throw std::runtime_error("Missing FRCRN tensor: " + key);
        return item->second;
    }

    // The model applies the two real-valued operations independently, including their biases.
    template <typename Real, typename Imaginary>
    static Tensor complex_layer(const Tensor& x, Real real_op, Imaginary imaginary_op) {
        const auto xr = x.select(-1, 0);
        const auto xi = x.select(-1, 1);
        return torch::stack({real_op(xr) - imaginary_op(xi), real_op(xi) + imaginary_op(xr)}, -1);
    }

    Tensor linear(const Tensor& x, const std::string& name) const {
        return torch::linear(x, weight(name + ".weight"), weight(name + ".bias"));
    }

    Tensor fsmn_layer(const Tensor& x, const std::string& name) const {
        const auto hidden = torch::relu(linear(x, name + ".linear"));
        const auto projected = torch::linear(hidden, weight(name + ".project.weight"));
        const auto channels = projected.transpose(1, 2).unsqueeze(-1);
        const auto padded = torch::constant_pad_nd(channels, {0, 0, 19, 0}, 0);
        const auto filtered = torch::conv2d(padded, weight(name + ".conv1.weight"), std::nullopt,
                                            {1, 1}, at::IntArrayRef{0, 0}, {1, 1}, channels.size(1));
        return x + (channels + filtered).squeeze(-1).transpose(1, 2);
    }

    Tensor complex_fsmn(const Tensor& x, const std::string& name) const {
        const auto filter = [&](const Tensor& input, std::string_view layer) {
            const auto real = name + ".fsmn_re_" + std::string(layer);
            const auto imag = name + ".fsmn_im_" + std::string(layer);
            return complex_layer(input, [&](const Tensor& v) { return fsmn_layer(v, real); },
                                 [&](const Tensor& v) { return fsmn_layer(v, imag); });
        };
        const auto batch = x.size(0);
        const auto channels = x.size(1);
        const auto bands = x.size(2);
        const auto frames = x.size(3);
        if (name.ends_with(".fsmn")) {
            const auto flattened = x.reshape({batch, channels * bands, frames, 2}).transpose(1, 2);
            return filter(filter(flattened, "L1"), "L2").transpose(1, 2).reshape(x.sizes());
        }
        const auto flattened = x.transpose(1, 3).reshape({batch * frames, bands, channels, 2});
        return filter(flattened, "L1").reshape({batch, frames, bands, channels, 2}).transpose(1, 3);
    }

    Tensor conv(const Tensor& x, const std::string& name, bool transpose, bool linear_projection) const {
        const auto apply = [&](const Tensor& v, const std::string& suffix) {
            const auto key = name + suffix;
            if (transpose) {
                return torch::conv_transpose2d(v, weight(key + ".weight"), weight(key + ".bias"),
                                               {2, 1}, {0, 1});
            }
            const std::int64_t step = linear_projection ? 1 : 2;
            const std::int64_t pad = linear_projection ? 0 : 1;
            return torch::conv2d(v, weight(key + ".weight"), weight(key + ".bias"),
                                 {step, 1}, at::IntArrayRef{0, pad});
        };
        return complex_layer(x, [&](const Tensor& v) { return apply(v, "_re"); },
                             [&](const Tensor& v) { return apply(v, "_im"); });
    }

    Tensor activation(const Tensor& x, const std::string& name) const {
        const auto normalize = [&](const Tensor& v, const std::string& key) {
            return torch::batch_norm(v, weight(key + ".weight"), weight(key + ".bias"),
                                     weight(key + ".running_mean"), weight(key + ".running_var"),
                                     false, 0.1, 1e-5, true);
        };
        const auto y = torch::stack({normalize(x.select(-1, 0), name + ".bn_re"),
                                     normalize(x.select(-1, 1), name + ".bn_im")}, -1);
        return torch::leaky_relu(y, 0.01);
    }

    Tensor squeeze_excitation(const Tensor& x, const std::string& name) const {
        const auto pooled = x.mean({2, 3});
        const auto gate = [&](const Tensor& v, const std::string& suffix) {
            const auto key = name + suffix;
            return torch::sigmoid(linear(torch::relu(linear(v, key + ".0")), key + ".2"));
        };
        const auto gates = complex_layer(pooled, [&](const Tensor& v) { return gate(v, ".fc_r"); },
                                         [&](const Tensor& v) { return gate(v, ".fc_i"); });
        return x * gates.unsqueeze(2).unsqueeze(3);
    }

    Tensor unet(Tensor x, const std::string& name) const {
        std::vector<Tensor> skips;
        skips.reserve(kUnetDepth - 1);
        for (int layer = 0; layer < kUnetDepth; ++layer) {
            const auto index = std::to_string(layer);
            if (layer > 0) x = complex_fsmn(x, name + ".fsmn_enc" + index);
            const auto encoder = name + ".encoder" + index;
            x = activation(conv(x, encoder + ".conv.conv", false, false), encoder + ".bn");
            if (layer < kUnetDepth - 1) skips.push_back(squeeze_excitation(x, name + ".se_layer_enc" + index));
        }
        x = complex_fsmn(x, name + ".fsmn");
        for (int layer = 0; layer < kUnetDepth; ++layer) {
            const auto index = std::to_string(layer);
            const auto decoder = name + ".decoder" + index;
            x = activation(conv(x, decoder + ".transconv.tconv", true, false), decoder + ".bn");
            if (layer == kUnetDepth - 1) break;
            x = complex_fsmn(x, name + ".fsmn_dec" + index);
            if (layer < kUnetDepth - 2) x = squeeze_excitation(x, name + ".se_layer_dec" + index);
            x = torch::cat({x, skips.back()}, 1);
            skips.pop_back();
        }
        return conv(x, name + ".linear.conv", false, true);
    }

    Tensor forward(const Tensor& wave) const {
        constexpr int hop = 320;
        constexpr int bins = 321;
        const auto transformed = torch::conv1d(wave.unsqueeze(1), weight("stft.weight"), {}, {hop});
        const auto spec = torch::stack({transformed.slice(1, 0, bins), transformed.slice(1, bins)}, -1).unsqueeze(1);
        const auto first = unet(spec, "unet");
        const auto mask = torch::tanh(unet(first, "unet2")) + torch::tanh(first);
        const auto real = spec.select(-1, 0) * mask.select(-1, 0) - spec.select(-1, 1) * mask.select(-1, 1);
        const auto imag = spec.select(-1, 0) * mask.select(-1, 1) + spec.select(-1, 1) * mask.select(-1, 0);
        const auto masked = torch::cat({real.squeeze(1), imag.squeeze(1)}, 1);
        const auto restored = torch::conv_transpose1d(masked, weight("istft.weight"), {}, {hop});
        const auto overlap = weight("istft.window").repeat({1, 1, masked.size(2)}).square();
        const auto divisor = torch::conv_transpose1d(overlap, weight("istft.enframe"), {}, {hop});
        return (restored / (divisor + 1e-8)).squeeze(1);
    }

    torch::Device device_;
    std::unordered_map<std::string, Tensor> weights_;
};

Tensor preprocess(const fs::path& path) {
    const auto original = core::decode_audio_channels(path);
    std::vector<float> samples;
    const auto channels = static_cast<std::size_t>(original.channels);
    samples.reserve(original.samples.size() / channels);
    for (std::size_t i = 0; i + channels <= original.samples.size(); i += channels) samples.push_back(original.samples[i]);
    if (samples.empty() || std::ranges::any_of(samples, [](float value) { return !std::isfinite(value); })) {
        throw std::runtime_error("音频为空或包含非有限采样值");
    }

    auto audio = torch::from_blob(samples.data(), {1, static_cast<std::int64_t>(samples.size())}, torch::kFloat32);
    if (original.sample_rate != kRate) audio = pipeline::resample_torchaudio(audio, original.sample_rate, kRate);
    auto norm = audio.to(torch::kFloat64);
    const double mean_power = norm.square().mean().item<double>();
    if (mean_power == 0) return torch::zeros_like(audio);
    const double target = std::pow(10.0, -25.0 / 20.0);
    norm.mul_(target / std::sqrt(mean_power));
    const auto power = norm.square();
    const auto active = power.masked_select(power > power.mean());
    if (active.numel() > 0) norm.mul_(target / std::sqrt(active.mean().item<double>()));
    return norm.to(torch::kFloat32);
}

void denoise_file(const Frcrn& model, const fs::path& input, const fs::path& output, std::stop_token stop) {
    if (fs::exists(output) && fs::equivalent(input, output)) {
        throw std::runtime_error("输入与输出不能是同一个文件");
    }
    const auto original = preprocess(input);
    detail::check_audio_batch_stop(stop);
    const auto restored = model.enhance(original, stop).contiguous();
    detail::check_audio_batch_stop(stop);
    if (restored.sizes() != original.sizes()) throw std::runtime_error("降噪输出长度异常");
    const auto* signal = restored.data_ptr<float>();
    std::vector<float> samples;
    samples.reserve(static_cast<std::size_t>(restored.numel()));
    for (std::int64_t i = 0; i < restored.numel(); ++i) {
        if (!std::isfinite(signal[i])) throw std::runtime_error("降噪产生了非有限采样值");
        // ModelScope casts scaled samples to int16 with wraparound.
        double sample = std::fmod(std::trunc(static_cast<double>(signal[i]) * 32768.0), 65536.0);
        if (sample >= 32768.0) sample -= 65536.0;
        if (sample < -32768.0) sample += 65536.0;
        samples.push_back(static_cast<float>(sample / 32768.0));
    }
    detail::check_audio_batch_stop(stop);
    core::write_wav_pcm16(output, samples, samples.size(), {kRate, 1});
}

}  // namespace

AudioBatchResult run_denoise(const DenoiseOptions& options, std::stop_token stop,
                             const AudioBatchProgressFn& progress) try {
    if (options.inputs.empty() || options.output.empty() || options.weights.empty() ||
        (options.device != "cpu" && options.device != "cuda")) {
        throw std::invalid_argument("--denoise 需要 --input、--out、--weights，设备为 cpu 或 cuda");
    }
    detail::check_audio_batch_stop(stop);
    const auto files = detail::audio_batch_files(options.inputs, stop);
    if (options.device == "cuda" && !torch::cuda::is_available()) throw std::runtime_error("CUDA 当前不可用");
    detail::prepare_audio_batch_output(options.inputs, options.output);
    if (progress) progress({.total = files.size()});
    detail::check_audio_batch_stop(stop);
    model::initialize();
    const torch::InferenceMode guard;
    const Frcrn denoiser(options.weights, torch::Device(options.device));
    detail::AudioBatchTargets targets(files, stop);
    return detail::process_audio_batch(files, stop, progress, [&](const fs::path& file, std::size_t& outputs) {
        auto filename = file.filename();
        if (!core::is_wav_path(file)) filename += L".wav";
        denoise_file(denoiser, file, targets.reserve(options.output / filename), stop);
        ++outputs;
    });
} catch (const detail::AudioBatchCancelled&) {
    return {.cancelled = true};
}

void print_denoise_usage() {
    std::println("  gsv_infer --denoise --input <文件或目录> --out <目录> --weights <FRCRN pytorch_model.bin>");
    std::println("      [--device cpu|cuda] 批量降噪，输出 16 kHz 单声道 PCM16 WAV。");
}

int run_denoise_cli(std::span<char*> args) {
    DenoiseOptions options;
    try {
        for (std::size_t i = 0; i < args.size(); ++i) {
            const std::string_view flag = args[i];
            if (flag == "--help" || flag == "-h") {
                print_denoise_usage();
                return 0;
            }
            if (++i == args.size()) throw std::invalid_argument(std::format("{} 需要一个值", flag));
            const std::string_view value = args[i];
            if (flag == "--input") options.inputs = {utf8::to_path(value)};
            else if (flag == "--out") options.output = utf8::to_path(value);
            else if (flag == "--weights") options.weights = utf8::to_path(value);
            else if (flag == "--device") options.device = value;
            else throw std::invalid_argument(std::format("未知降噪参数: {}", flag));
        }
        const auto result = run_denoise(options, {}, [](const AudioBatchProgress& update) {
            if (update.file.empty()) return;
            if (!update.error.empty()) {
                log::error("{}: {}", utf8::to_utf8(update.file), update.error);
                return;
            }
            auto filename = update.file.filename();
            if (!core::is_wav_path(update.file)) filename += L".wav";
            log::info("降噪完成 {}", utf8::to_utf8(filename));
        });
        log::info("降噪完成: {} / {} 个文件", result.succeeded, result.succeeded + result.failed);
        return result.failed == 0 ? 0 : 1;
    } catch (const std::invalid_argument& error) {
        log::error("{}", error.what());
        return 2;
    } catch (const std::exception& error) {
        log::error("降噪失败: {}", error.what());
        return 1;
    }
}

}  // namespace gsv::train
