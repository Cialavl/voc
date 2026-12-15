#include <torch/torch.h>

#ifdef GSV_WITH_CUDA
#include <ATen/native/ConvUtils.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/util/ScopeExit.h>
namespace at::native {
void raw_cudnn_convolution_forward_out_v7(const Tensor&, const Tensor&, const Tensor&, IntArrayRef,
                                          IntArrayRef, IntArrayRef, int64_t, bool, bool, bool);
}
#endif

#include <cctype>
#include <cmath>

import std;
import voc.audio.resample.tensor;
import gsv.core;
import rvc.io;
import rvc.models.roformer;
import rvc.models.vr_dsp;
import rvc.models.vr_network;
import voc.audio.batch.detail;
import voc.models.uvr.foxjoy.uvr_foxjoy;
import voc.models.uvr.hp2.uvr_hp2;

import gsv.paths;
import gsv.utf8.paths;
import gsv.torch_environment;
namespace gsv::train {
namespace {

namespace fs = std::filesystem;
using torch::Tensor;
#ifdef GSV_WITH_CUDA
Tensor hp3_convolution(const Tensor& x, const Tensor& kernel, const std::optional<Tensor>& bias,
                       at::IntArrayRef stride, at::IntArrayRef padding, at::IntArrayRef dilation, int64_t groups) {
    const auto format = at::native::cudnn_conv_suggest_memory_format(x, kernel);
    auto y = at::empty(at::native::conv_output_size(x.sizes(), kernel.sizes(), padding, stride, dilation),
                       x.options().memory_format(format));
    const auto& context = at::globalContext();
    at::native::raw_cudnn_convolution_forward_out_v7(y, x.contiguous(format), kernel.contiguous(format),
        padding, stride, dilation, groups, context.benchmarkCuDNN(),
        context.deterministicCuDNN() || context.deterministicAlgorithms(), context.allowTF32CuDNN());
    if (bias) y.add_(bias->view({1,-1,1,1}));
    return y;
}
#endif
constexpr int kRate = 44100;
constexpr int kBins = 672;
constexpr int kWindow = 512;
constexpr int kMirrorBegin = 379;
constexpr int kMirrorEnd = 480;

struct Band {
    int fft;
    int hop;
    int first;
    int stop;
    int high_start;
    int high_stop;
    int low_start;
    int low_stop;
};

// GPT-SoVITS tools/uvr5/lib/lib_v5/modelparams/4band_v2.json.
constexpr std::array<Band, 4> kBands = {{
    {640, 80, 0, 85, 0, 0, 25, 53},
    {320, 80, 4, 87, 25, 11, 31, 62},
    {512, 160, 17, 216, 48, 23, 139, 210},
    {960, 480, 78, 383, 130, 85, 0, 0},
}};

Tensor upsample_fourier(const Tensor& input, int scale) {
    const auto length = input.size(1);
    auto spectrum = torch::fft_rfft(input);
    if (length % 2 == 0) spectrum.select(-1, spectrum.size(-1) - 1).mul_(0.5);
    return torch::fft_irfft(spectrum, length * scale) * scale;
}

class VrSeparator : private rvc::models::VrNetwork {
public:
    VrSeparator(const fs::path& path, torch::Device device) : VrNetwork(path, device), device_(device) {
        deecho_ = weights_.contains("stg1_low_band_net.0.lstm_dec2.lstm.weight_ih_l0");
        const auto& output = weight("out.weight");
        if (!output.sizes().equals({2, 64, 1, 1}) && !(deecho_ && output.sizes().equals({2, 48, 1, 1}))) {
            throw std::runtime_error("权重与 UVR VR 或 DeEcho 网络结构不匹配");
        }
        auto name = utf8::to_utf8(path.filename());
        std::ranges::transform(name, name.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        mask_is_vocal_ = deecho_ || name.find("hp3") != name.npos;
#ifdef GSV_WITH_CUDA
        if (device.is_cuda() && !deecho_ && mask_is_vocal_) conv_kernel_ = hp3_convolution;
#endif
    }

    std::pair<Tensor, Tensor> separate(const Tensor& wave, int aggression, std::stop_token stop) const {
        detail::check_audio_batch_stop(stop);
        // Upstream runs the four-band analysis and synthesis on the CPU for either network device.
        const auto input = wave.to(torch::kCPU);
        const auto middle = rvc::models::vr::polyphase(input, 44100, 14700);
        const auto low = rvc::models::vr::polyphase(middle, 14700, 7350);
        const std::array<Tensor, 4> audio = {low, low, middle, input};
        std::array<Tensor, 4> specs;
        auto frames = input.size(1);
        for (std::size_t i = 0; i < kBands.size(); ++i) {
            const auto& band = kBands[i];
            // librosa applies SciPy's float64 Hann window before storing a complex64 spectrum.
            const auto window = torch::hann_window(band.fft, input.options().dtype(torch::kFloat64));
            specs[i] = torch::stft(audio[i].to(torch::kFloat64), band.fft, band.hop, band.fft, window,
                                   true, "constant", false, true, true).to(torch::kComplexFloat);
            frames = std::min(frames, specs[i].size(2));
        }
        if (frames < 2) throw std::invalid_argument("UVR 音频不足一个 480 样本步长");
        auto combined = torch::zeros({2, kBins + 1, frames}, specs.back().options());
        int offset = 0;
        for (std::size_t i = 0; i < kBands.size(); ++i) {
            const auto& band = kBands[i];
            const int width = band.stop - band.first;
            combined.slice(1, offset, offset + width)
                .copy_(specs[i].slice(1, band.first, band.stop).slice(2, 0, frames));
            offset += width;
        }
        double gain = 1.0;
        for (int i = 669; i < kBins; ++i) {
            gain = std::pow(10.0, -(i - 668) * (3.5 - gain) / 20.0);
            combined.select(1, i).mul_(gain);
        }
        const auto high = specs.back().slice(1, kMirrorBegin, kMirrorEnd).slice(2, 0, frames);
        float peak = 0;
        const auto magnitude = rvc::models::vr::normalized_magnitude(combined, &peak);
        if (peak == 0) {
            const auto silent = torch::zeros({2, (frames - 1) * kBands.back().hop}, wave.options());
            return {silent, silent};
        }
        const int context = deecho_ ? 64 : 128;
        const int region = kWindow - 2 * context;
        const auto right_padding = region - (frames % region) + context;
        const auto padded = torch::constant_pad_nd(magnitude, {context, right_padding}, 0).unsqueeze(0);
        const auto phase = torch::polar(torch::ones_like(magnitude), combined.angle());
        auto masked = torch::empty_like(combined);
        for (std::int64_t i = 0; i < frames; i += region) {
            detail::check_audio_batch_stop(stop);
            const auto count = std::min<std::int64_t>(region, frames - i);
            const auto input_window = padded.slice(3, i, i + kWindow).to(device_);
            const auto prediction = deecho_ ? cascaded_mask(input_window, kBins) * input_window : infer(input_window, aggression);
            const auto region_prediction = prediction.squeeze(0).slice(2, context, context + count).to(torch::kCPU);
            masked.slice(2, i, i + count)
                .copy_(region_prediction * peak * phase.slice(2, i, i + count));
        }
        detail::check_audio_batch_stop(stop);
        auto predicted = reconstruct(masked, high).to(torch::kCPU);
        auto residual = reconstruct(combined - masked, high).to(torch::kCPU);
        if (mask_is_vocal_) return {std::move(predicted), std::move(residual)};
        return {std::move(residual), std::move(predicted)};
    }

private:

    Tensor infer(const Tensor& mix, int aggression) const {
        const auto full = aspp_mask(mix, kBins);
        constexpr int split = kBands.front().stop;
        const double value = aggression / 100.0;
        return torch::cat({full.slice(2, 0, split).pow(1.0 + value / 3),
                           full.slice(2, split).pow(1.0 + value)}, 2) * mix;
    }

    Tensor reconstruct(const Tensor& combined, const Tensor& high) const {
        auto mirrored = combined.slice(1, 658 - (kMirrorEnd - kMirrorBegin), 658).abs().flip({1});
        const auto high_band = torch::where(high.abs() <= mirrored, high, torch::polar(mirrored, high.angle()));
        Tensor audio;
        int offset = 0;
        for (std::size_t i = 0; i < kBands.size(); ++i) {
            const auto& band = kBands[i];
            const int width = band.stop - band.first;
            auto spec = torch::zeros({2, band.fft / 2 + 1, combined.size(2)},
                                     combined.options().dtype(torch::kComplexDouble));
            spec.slice(1, band.first, band.stop).copy_(combined.slice(1, offset, offset + width));
            offset += width;
            if (i == 3) spec.slice(1, kMirrorBegin, kMirrorEnd).copy_(high_band);
            if (band.high_start > 0) {
                spec.slice(1, 0, band.high_stop + 1).zero_();
                for (int b = band.high_start; b > band.high_stop; --b) {
                    spec.select(1, b).mul_(1.0 - static_cast<double>(band.high_start - b + 1) /
                                                    (band.high_start - band.high_stop));
                }
            }
            if (band.low_start > 0) {
                spec.slice(1, band.low_stop).zero_();
                for (int b = band.low_start; b < band.low_stop; ++b) {
                    spec.select(1, b).mul_(1.0 - static_cast<double>(b - band.low_start + 1) /
                                                    (band.low_stop - band.low_start));
                }
            }
            const auto window = torch::hann_window(band.fft, combined.options().dtype(torch::kFloat64));
            auto piece = torch::istft(spec, band.fft, band.hop, band.fft, window);
            audio = audio.defined() ? audio + piece : piece;
            if (i == 1) audio = upsample_fourier(audio, 2);
            if (i == 2) audio = upsample_fourier(audio, 3);
        }
        return audio;
    }

    torch::Device device_;
    bool deecho_ = false;
    bool mask_is_vocal_ = false;
};

// ============================================================================
// 官方 UVR5 模型枚举（GPT-SoVITS/tools/uvr5/webui.py:21-25）
//   for name in os.listdir(weight_uvr5_root):
//       if name.endswith(".pth") or name.endswith(".ckpt") or "onnx" in name:
//           uvr5_names.append(name.replace(".pth","").replace(".ckpt",""))
// 即：.pth/.ckpt 去扩展名进下拉；名字里含 "onnx" 的条目（文件或目录）原样进下拉。
// C++ 侧权重放在 out/models/uvr 的子目录里，因此递归枚举并把相对路径打印出来。
// ============================================================================
std::string lower_ascii(std::string text) {
    std::ranges::transform(text, text.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return text;
}

std::vector<UvrPreset> scan_uvr_presets(const fs::path& root, std::stop_token stop) {
    std::vector<UvrPreset> presets;
    std::error_code ec;
    if (!fs::is_directory(root, ec)) {
        if (ec && ec != std::errc::no_such_file_or_directory)
            throw fs::filesystem_error("无法读取 UVR 模型目录", root, ec);
        return presets;
    }
    for (const auto& entry : fs::recursive_directory_iterator(root)) {
        if (stop.stop_requested()) return {};
        const auto name = utf8::to_utf8(entry.path().filename());
        if (entry.is_directory()) {
            if (name.find("onnx") != std::string::npos) {
                presets.push_back({name, entry.path(), true});
            }
            continue;
        }
        if (!entry.is_regular_file()) continue;
        const auto extension = lower_ascii(utf8::to_utf8(entry.path().extension()));
        if (extension == ".pth" || extension == ".ckpt") {
            presets.push_back({utf8::to_utf8(entry.path().stem()), entry.path()});
        } else if (extension == ".onnx" || name.find("onnx") != std::string::npos) {
            presets.push_back({name, entry.path()});
        }
    }
    std::ranges::sort(presets, [](const UvrPreset& left, const UvrPreset& right) {
        return left.name == right.name ? left.path < right.path : left.name < right.name;
    });
    return presets;
}

fs::path default_uvr_models_dir() { return core::project_root() / "out" / "models" / "uvr"; }

fs::path resolve_uvr_weights(const fs::path& path) {
    if (!fs::is_directory(path)) return path;
    const auto vocals = path / "vocals.onnx";
    if (fs::is_regular_file(vocals)) return vocals;
    for (const auto& entry : fs::recursive_directory_iterator(path)) {
        if (entry.is_regular_file() && lower_ascii(utf8::to_utf8(entry.path().extension())) == ".onnx") {
            return entry.path();
        }
    }
    throw std::invalid_argument("onnx 预设目录里没有 .onnx 权重: " + utf8::to_utf8(path));
}

fs::path resolve_uvr_preset(const fs::path& root, const std::string& preset,
                            const std::vector<UvrPreset>& presets) {
    for (const UvrPreset& candidate : presets) {
        if (candidate.name == preset) return resolve_uvr_weights(candidate.path);
    }
    std::string available;
    for (const UvrPreset& candidate : presets) {
        if (!available.empty()) available += ", ";
        available += candidate.name;
    }
    throw std::invalid_argument(std::format("未知 UVR 预设 '{}'（{} 下可用: {}）；先用 --list-models 查看",
                                            preset, utf8::to_utf8(root), available));
}

Tensor load_audio(const fs::path& file, int rate = kRate) {
    auto source = core::decode_audio_channels(file);
    if (source.samples.empty() || !std::ranges::all_of(source.samples, [](float sample) { return std::isfinite(sample); })) {
        throw std::invalid_argument("UVR 音频为空或包含非有限值");
    }
    auto stereo = voc::audio::mix_decoded_channels(source.samples, source.channels, source.channel_mask, true);
    if (source.channels != 2 || source.sample_rate != kRate) {
        // UVR's source front end reformats to PCM16 stereo before the model sees
        // the file. FFmpeg sends a mono center channel to each side at -3 dB.
        const auto left = voc::audio::resample_decoder_mono(stereo[0], source.sample_rate, kRate);
        const auto right = source.channels == 1 ? left :
            voc::audio::resample_decoder_mono(stereo[1], source.sample_rate, kRate);
        stereo = torch::stack({left,right}).mul_(32768).round_().clamp_(-32768,32767).div_(32768);
    }
    if (rate == kRate) return stereo;
    return torch::cat({voc::audio::resample_torchaudio(stereo.slice(0,0,1), kRate, rate),
                       voc::audio::resample_torchaudio(stereo.slice(0,1,2), kRate, rate)}, 0);
}

void write_stem(const fs::path& file, const Tensor& wave, bool wrap,
                rvc::io::AudioFormat format, int bitrate, int rate = kRate) {
    const auto channels = static_cast<int>(wave.size(0));
    const auto interleaved = wave.transpose(0, 1).to(torch::kFloat64).contiguous();
    const auto* data = interleaved.data_ptr<double>();
    std::vector<float> samples(interleaved.numel());
    for (std::size_t i = 0; i < samples.size(); ++i) {
        const auto sample = data[i];
        if (!std::isfinite(sample)) throw std::runtime_error("UVR 输出包含非有限值");
        const auto value = static_cast<double>(sample) * 32768.0;
        auto scaled = std::clamp(std::floor(value), -32768.0, 32767.0);
        if (wrap) {
            scaled = std::fmod(std::trunc(value), 65536.0);
            if (scaled >= 32768.0) scaled -= 65536.0;
            if (scaled < -32768.0) scaled += 65536.0;
        }
        samples[i] = static_cast<float>(scaled / 32768.0);
    }
    if (format == rvc::io::AudioFormat::Wav) {
        core::write_wav_pcm16(file, samples, static_cast<std::size_t>(wave.size(1)), {rate, channels});
        return;
    }
    std::vector<std::int16_t> pcm;
    pcm.reserve(samples.size());
    for (const float sample : samples) pcm.push_back(static_cast<std::int16_t>(sample * 32768.0f));
    if (const auto encoded = rvc::io::encode_pcm16_file(file, pcm, rate, channels, format, bitrate); !encoded) {
        throw std::runtime_error(encoded.error());
    }
}

}  // namespace

std::vector<UvrPreset> list_uvr_presets(const fs::path& root, std::stop_token stop) {
    return scan_uvr_presets(root.empty() ? default_uvr_models_dir() : root, stop);
}

void print_uvr_usage() {
    std::println("  gsv_infer --uvr --input <文件或目录> --out <目录> --weights <VR/DeEcho .pth、FoxJoy .onnx、Roformer .ckpt>");
    std::println("  gsv_infer --uvr --input <文件或目录> --out <目录> --preset <预设名> [--models-dir <权重目录>]");
    std::println("  gsv_infer --uvr --list-models [--models-dir <权重目录>]   枚举可用预设（官方 uvr5 webui 口径）");
    std::println("      [--device cpu|cuda|dml] [--agg 10] [--vocal-out <目录>] [--instrument-out <目录>]");
    std::println("      [--format wav|flac|mp3|m4a]（默认 flac，与官方 uvr5 webui 一致） [--bitrate 192]");
    std::println("      [--config <Roformer YAML>] 可省略并自动读取同名 .yaml。");
    std::println("      --models-dir 默认 <工程根>/out/models/uvr（递归枚举 .pth/.ckpt 与名字含 onnx 的条目）。");
    std::println("      VR 分离人声与伴奏，DeEcho 与 FoxJoy 输出处理后音频和残差。DML 适用于 FoxJoy。");
}

AudioBatchResult run_uvr(const UvrOptions& options, std::stop_token stop,
                         const AudioBatchProgressFn& progress) try {
    detail::check_audio_batch_stop(stop);
    auto weights = resolve_uvr_weights(options.weights);
    auto config = options.config;
    if (!options.preset.empty()) {
        if (!weights.empty()) throw std::invalid_argument("--preset 与 --weights 不能同时使用");
        const auto root = options.models_dir.empty() ? default_uvr_models_dir() : options.models_dir;
        const auto presets = list_uvr_presets(root, stop);
        if (stop.stop_requested()) return {.cancelled = true};
        weights = resolve_uvr_preset(root, options.preset, presets);
        log::info("UVR 预设 {} -> {}", options.preset, utf8::to_utf8(weights));
    }
    const auto& vocal_dir = options.vocal_dir.empty() ? options.output : options.vocal_dir;
    const auto& instrument_dir = options.instrument_dir.empty() ? options.output : options.instrument_dir;
    const auto weight_type = lower_ascii(utf8::to_utf8(weights.extension()));
    const bool onnx = weight_type == ".onnx";
    const bool is_roformer = weight_type == ".ckpt" || !config.empty();
    const auto& device = options.device;
    // R10：模型只接受具体设备；自动模式由增强服务按权重模型族解析后传入。
    // FoxJoy（.onnx）支持 CPU/CUDA/DirectML，VR/HP2 与 Roformer 只支持 CPU/CUDA。
    if (device == "auto") {
        throw std::invalid_argument("UVR 自动设备必须由增强服务解析为具体设备（cpu/cuda/dml），模型不再接受 auto");
    }
    const bool device_supported = onnx ? (device == "cpu" || device == "cuda" || device == "dml")
                                      : (device == "cpu" || device == "cuda");
    if (options.inputs.empty() || (vocal_dir.empty() && instrument_dir.empty()) || weights.empty() ||
        !device_supported) {
        throw std::invalid_argument(
            onnx ? "--uvr 需要输入、输出目录和权重。FoxJoy ONNX 权重可用设备为 cpu、cuda 或 dml"
                 : "--uvr 需要输入、输出目录和权重。VR/HP2 与 Roformer 权重可用设备为 cpu 或 cuda");
    }
    const auto format = rvc::io::parse_audio_format(options.format);
    if (!format) throw std::invalid_argument("--format 需要 wav、flac、mp3 或 m4a");
    if (options.bitrate < 32 || options.bitrate > 320) {
        throw std::invalid_argument("--bitrate 需要 32 到 320 之间的整数 kbps");
    }
    const int aggression = options.aggression;
    if (aggression < 0 || aggression > 20) throw std::invalid_argument("--agg 需要 0 到 20 的整数");
    const auto files = detail::audio_batch_files(options.inputs, stop);
    if (!onnx && device == "cuda" && !torch::cuda::is_available()) throw std::runtime_error("CUDA 当前不可用");
    for (const auto& directory : {vocal_dir, instrument_dir}) {
        detail::prepare_audio_batch_output(options.inputs, directory);
    }
    if (progress) progress({.total = files.size()});
    detail::check_audio_batch_stop(stop);
    model::initialize();
    const torch::InferenceMode guard;
    const auto extension = rvc::io::audio_format_name(*format);
#ifdef GSV_WITH_CUDA
    const auto release_cache = c10::make_scope_exit([&] {
        if (device == "cuda") {
            try {
                c10::cuda::CUDACachingAllocator::emptyCache();
            } catch (const std::exception& error) {
                log::warn("UVR 释放 CUDA 缓存失败: {}", error.what());
            }
        }
    });
#endif
    std::optional<VrSeparator> vr;
    std::optional<FoxJoy> foxjoy;
    std::optional<rvc::models::Roformer> roformer;
    if (onnx) {
        foxjoy.emplace(weights, device);
    } else if (is_roformer) {
        if (config.empty()) {
            auto sidecar = weights;
            sidecar.replace_extension(".yaml");
            if (fs::is_regular_file(sidecar)) config = sidecar;
        }
        roformer.emplace(weights, config, torch::Device(device));
    } else {
        vr.emplace(weights, torch::Device(device));
    }

    detail::AudioBatchTargets targets(files, stop);
    return detail::process_audio_batch(files, stop, progress, [&](const fs::path& file, std::size_t& outputs) {
        const auto write = [&](const fs::path& directory, const std::string& name,
                               const Tensor& wave, bool wrap, int rate = kRate) {
            if (directory.empty()) return;
            const auto target = targets.reserve(directory / utf8::to_path(name));
            if (fs::exists(target) && fs::equivalent(file, target)) {
                throw std::invalid_argument("输入与输出不能是同一个文件");
            }
            write_stem(target, wave, wrap, *format, options.bitrate, rate);
            ++outputs;
        };
        if (roformer) {
            const auto rate = roformer->sample_rate();
            const auto audio = load_audio(file, rate);
            detail::check_audio_batch_stop(stop);
            const auto stems = roformer->separate(audio, stop);
            detail::check_audio_batch_stop(stop);
            for (std::size_t i = 0; i < stems.size(); ++i) {
                write(i == 0 ? vocal_dir : instrument_dir,
                    std::format("{}_{}.{}", utf8::to_utf8(file.stem()), stems[i].name, extension),
                    stems[i].audio, false, rate);
            }
            return;
        }
        const auto name = utf8::to_utf8(file.filename());
        const auto audio = load_audio(file);
        detail::check_audio_batch_stop(stop);
        if (foxjoy) {
            const auto cpu_audio = audio.to(torch::kCPU, torch::kFloat32).contiguous();
            const auto frames = cpu_audio.size(1);
            const float* input_samples = cpu_audio.data_ptr<float>();
            std::vector<float> interleaved(static_cast<std::size_t>(2 * frames));
            for (std::int64_t i = 0; i < frames; ++i) {
                interleaved[static_cast<std::size_t>(2 * i)] = input_samples[i];
                interleaved[static_cast<std::size_t>(2 * i + 1)] = input_samples[frames + i];
            }
            const auto wet_samples = foxjoy->reverb(interleaved, stop);
            const auto wet = torch::from_blob(const_cast<float*>(wet_samples.data()), {2, frames},
                                              torch::kFloat32).clone();
            detail::check_audio_batch_stop(stop);
            write(vocal_dir, std::format("{}_main_vocal.{}", name, extension), audio - wet, false);
            write(instrument_dir, std::format("{}_others.{}", name, extension), wet, false);
            return;
        }
        const auto [voices, accompaniment] = vr->separate(audio, aggression, stop);
        detail::check_audio_batch_stop(stop);
        write(vocal_dir, std::format("vocal_{}_{}.{}", name, aggression, extension), voices, true);
        write(instrument_dir, std::format("instrument_{}_{}.{}", name, aggression, extension),
              accompaniment, true);
    });
} catch (const detail::AudioBatchCancelled&) {
    return {.cancelled = true};
}

int run_uvr_cli(std::span<char*> args) {
    UvrOptions options;
    bool list_models = false;
    try {
        for (std::size_t i = 0; i < args.size(); ++i) {
            const std::string_view flag = args[i];
            if (flag == "--help" || flag == "-h") {
                print_uvr_usage();
                return 0;
            }
            if (flag == "--list-models") {
                list_models = true;
                continue;
            }
            if (++i == args.size()) throw std::invalid_argument(std::format("{} 需要一个值", flag));
            const std::string_view value = args[i];
            if (flag == "--input") options.inputs = {utf8::to_path(value)};
            else if (flag == "--out") options.output = utf8::to_path(value);
            else if (flag == "--vocal-out") options.vocal_dir = utf8::to_path(value);
            else if (flag == "--instrument-out") options.instrument_dir = utf8::to_path(value);
            else if (flag == "--weights") options.weights = utf8::to_path(value);
            else if (flag == "--config") options.config = utf8::to_path(value);
            else if (flag == "--preset") options.preset = value;
            else if (flag == "--models-dir") options.models_dir = utf8::to_path(value);
            else if (flag == "--device") options.device = value;
            else if (flag == "--format") {
                if (!rvc::io::parse_audio_format(value)) throw std::invalid_argument("--format 需要 wav、flac、mp3 或 m4a");
                options.format = value;
            } else if (flag == "--bitrate" || flag == "--agg") {
                const bool bitrate = flag == "--bitrate";
                auto& integer = bitrate ? options.bitrate : options.aggression;
                const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), integer);
                if (error != std::errc{} || end != value.data() + value.size() ||
                    integer < (bitrate ? 32 : 0) || integer > (bitrate ? 320 : 20)) {
                    throw std::invalid_argument(bitrate ? "--bitrate 需要 32 到 320 之间的整数 kbps" : "--agg 需要 0 到 20 的整数");
                }
            } else throw std::invalid_argument(std::format("未知 UVR 参数: {}", flag));
        }
        if (list_models) {
            const auto root = options.models_dir.empty() ? default_uvr_models_dir() : options.models_dir;
            const auto presets = list_uvr_presets(root);
            if (presets.empty()) {
                throw std::invalid_argument("没有在 " + utf8::to_utf8(root) +
                                            " 找到 UVR 权重（.pth/.ckpt/.onnx 或名字含 onnx 的条目）");
            }
            std::println("UVR 预设（{}，共 {} 个）:", utf8::to_utf8(root), presets.size());
            for (const auto& item : presets) {
                std::println("  {:<44} {}", item.name, utf8::to_utf8(item.path.lexically_relative(root)));
            }
            return 0;
        }
        const auto result = run_uvr(options, {}, [](const AudioBatchProgress& update) {
            if (update.file.empty()) return;
            if (update.error.empty()) log::info("UVR 完成 {}", utf8::to_utf8(update.file.filename()));
            else log::error("{}: {}", utf8::to_utf8(update.file), update.error);
        });
        log::info("UVR 完成: {} / {} 个文件", result.succeeded, result.succeeded + result.failed);
        return result.failed == 0 ? 0 : 1;
    } catch (const std::invalid_argument& error) {
        log::error("{}", error.what());
        return 2;
    } catch (const std::exception& error) {
        log::error("UVR 失败: {}", error.what());
        return 1;
    }
}

}  // namespace gsv::train
