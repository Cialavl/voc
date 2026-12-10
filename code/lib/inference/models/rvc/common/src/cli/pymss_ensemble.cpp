#include "cli/pymss.hpp"
#include "cli/pymss_audio.hpp"

#include "rvc/core/audio.hpp"
#include "rvc/core/utf8_path.hpp"
#include "rvc/io/audio_encoder.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <print>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <vector>

namespace {
namespace fs = std::filesystem;
namespace io = rvc::io;
using rvc::core::utf8_path;

int bitrate(std::string_view value) {
    if (value.ends_with('k') || value.ends_with('K')) value.remove_suffix(1);
    int result{};
    const auto parsed = std::from_chars(value.data(), value.data() + value.size(), result);
    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() || result < 32 || result > 1024) {
        throw std::invalid_argument("无效的音频码率");
    }
    return result;
}

torch::Tensor combine(const torch::Tensor& input, const torch::Tensor& weights, std::string_view method) {
    if (method == "avg") {
        auto shape = std::vector<std::int64_t>(input.dim(), 1);
        shape.front() = weights.numel();
        return (input * weights.view(shape)).sum(0) / weights.sum();
    }
    if (method == "min" || method == "max") {
        const auto magnitude = input.abs();
        const auto indices = method == "min" ? magnitude.argmin(0, true) : magnitude.argmax(0, true);
        return input.gather(0, indices).squeeze(0);
    }
    auto ordered = input;
    if (input.is_complex()) {
        // NumPy orders complex values by real part, using the imaginary part for ties.
        ordered = ordered.gather(0, torch::argsort(torch::imag(ordered), true, 0, false));
        ordered = ordered.gather(0, torch::argsort(torch::real(ordered), true, 0, false));
    } else {
        ordered = std::get<0>(torch::sort(ordered, 0));
    }
    const auto size = ordered.size(0);
    const auto upper = ordered.select(0, size / 2);
    if (size % 2 != 0) return upper;
    return (upper + ordered.select(0, size / 2 - 1)) * 0.5;
}

} // namespace

int run_pymss_ensemble_cli(std::span<const std::string> arguments) try {
    std::vector<fs::path> inputs;
    std::vector<float> weights;
    fs::path output;
    std::string algorithm = "avg_wave";
    std::string output_format;
    int wav_bits = 32;
    int flac_bits = 16;
    int mp3_rate = 320;
    int m4a_rate = 512;
    io::M4aOptions m4a;
    for (std::size_t index = 0; index < arguments.size(); ++index) {
        const auto& key = arguments[index];
        if (key == "-h" || key == "--help") {
            std::println("rvc_cli pymss ensemble FILE FILE... -o FILE [-a ALGORITHM] [-w WEIGHT WEIGHT...] [--m4a-codec NAME] [--m4a-aac-at-quality N]");
            std::println("    avg_wave | median_wave | min_wave | max_wave | avg_fft | median_fft | min_fft | max_fft");
            return 0;
        }
        if (!key.starts_with('-')) {
            inputs.push_back(utf8_path(key));
            continue;
        }
        if (key == "--weights" || key == "-w") {
            const auto start = weights.size();
            while (index + 1 < arguments.size()) {
                const auto& value = arguments[index + 1];
                float weight{};
                const auto parsed = std::from_chars(value.data(), value.data() + value.size(), weight);
                if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size()) break;
                if (!std::isfinite(weight)) throw std::invalid_argument("集成权重必须为有限值");
                weights.push_back(weight);
                ++index;
            }
            if (weights.size() == start) throw std::invalid_argument("请提供至少一个数值权重");
            continue;
        }
        if (++index == arguments.size()) throw std::invalid_argument("参数缺少值: " + key);
        const auto& value = arguments[index];
        if (key == "--output" || key == "-o") output = utf8_path(value);
        else if (key == "--algorithm" || key == "-a") algorithm = value;
        else if (key == "--format") output_format = value;
        else if (key == "--mp3-bit-rate") mp3_rate = bitrate(value);
        else if (key == "--m4a-bit-rate") m4a_rate = bitrate(value);
        else if (key == "--m4a-codec") m4a.codec = value;
        else if (key == "--m4a-aac-at-quality") m4a.aac_at_quality = pymss_aac_at_quality(value);
        else if (key == "--wav-bit-depth" && value == "FLOAT") wav_bits = 32;
        else if (key == "--wav-bit-depth" && value == "PCM_16") wav_bits = 16;
        else if (key == "--wav-bit-depth" && value == "PCM_24") wav_bits = 24;
        else if (key == "--flac-bit-depth" && value == "PCM_16") flac_bits = 16;
        else if (key == "--flac-bit-depth" && value == "PCM_24") flac_bits = 24;
        else throw std::invalid_argument("无效的集成参数: " + key);
    }
    if (inputs.size() < 2 || output.empty()) throw std::invalid_argument("至少需要两个音频文件和输出路径");
    if (output_format.empty() && !output.has_extension()) output.replace_extension(".wav");
    if (weights.empty()) weights.assign(inputs.size(), 1.0F);
    if (weights.size() != inputs.size()) throw std::invalid_argument("输入文件和权重的数量必须相同");
    const std::string_view operation = algorithm;
    const auto separator = operation.find('_');
    const auto method = operation.substr(0, separator);
    const auto domain = separator == std::string_view::npos ? std::string_view{} : operation.substr(separator + 1);
    const bool fft = domain == "fft";
    if ((!fft && domain != "wave") ||
        (method != "avg" && method != "median" && method != "min" && method != "max")) {
        throw std::invalid_argument("未知集成算法: " + algorithm);
    }
    const torch::InferenceMode no_grad;
    const auto ensemble_weights = torch::tensor(weights, torch::kFloat32);
    const float sum = ensemble_weights.sum().item<float>();
    if (method == "avg" && (!std::isfinite(sum) || std::abs(sum) <= 1.0e-8F)) {
        throw std::invalid_argument("加权平均的权重和必须非零且有限");
    }

    std::vector<torch::Tensor> waves;
    int sample_rate = 0;
    std::int64_t channels = 0;
    std::int64_t length = std::numeric_limits<std::int64_t>::max();
    for (const auto& input : inputs) {
        if (fs::exists(output) && fs::equivalent(input, output)) throw std::invalid_argument("输入与输出文件相同");
        auto audio = rvc::core::load_audio_channels(input);
        if (!audio) throw std::runtime_error(audio.error());
        if (waves.empty()) {
            sample_rate = audio->sample_rate;
            channels = audio->samples.size(0);
        }
        if (audio->sample_rate != sample_rate || audio->samples.size(0) != channels) {
            throw std::invalid_argument("输入的采样率和声道数必须一致");
        }
        length = std::min(length, audio->samples.size(1));
        waves.push_back(std::move(audio->samples));
    }
    if (length <= 0) throw std::invalid_argument("输入音频为空");
    for (auto& wave : waves) wave = wave.narrow(1, 0, length);
    const auto tracks = torch::stack(waves);
    torch::Tensor mixed;
    if (fft) {
        constexpr int fft_size = 2048, hop = 1024;
        const auto window = torch::hann_window(fft_size);
        const auto spec = torch::stft(tracks.flatten(0, 1), fft_size, hop, fft_size, window,
                                      true, "constant", false, true, true).unflatten(0, {tracks.size(0), channels});
        mixed = torch::istft(combine(spec, ensemble_weights, method), fft_size, hop, fft_size, window,
                            true, false, true, length);
    } else {
        mixed = combine(tracks, ensemble_weights, method);
    }
    write_pymss_audio(output, mixed, sample_rate, output_format, wav_bits, flac_bits, mp3_rate, m4a_rate, m4a);
    std::println("已集成 {} 个文件（{} Hz，{} 声道，{} 帧）", inputs.size(), sample_rate, channels, length);
    return 0;
} catch (const std::invalid_argument& error) {
    std::println(stderr, "PyMSS: {}", error.what());
    return 2;
} catch (const std::exception& error) {
    std::println(stderr, "PyMSS: {}", error.what());
    return 1;
}

int pymss_aac_at_quality(std::string_view value) {
    if (value.starts_with('+')) {
        value.remove_prefix(1);
        if (value.starts_with('-')) throw std::invalid_argument("--m4a-aac-at-quality 需要整数");
    }
    int quality = 0;
    const auto parsed = std::from_chars(value.data(), value.data() + value.size(), quality);
    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size())
        throw std::invalid_argument("--m4a-aac-at-quality 需要整数");
    return quality;
}

void write_pymss_audio(const fs::path& output, const torch::Tensor& mixed, int sample_rate,
                       std::string output_format, int wav_bits, int flac_bits, int mp3_rate, int m4a_rate,
                       const io::M4aOptions& m4a) {
    const auto interleaved = mixed.transpose(0, 1).contiguous();
    if (!torch::isfinite(interleaved).all().item<bool>()) throw std::runtime_error("音频集成结果包含非有限值");
    if (output_format.empty()) {
        output_format = output.extension().string();
        if (!output_format.empty()) output_format.erase(0, 1);
    }
    const auto format = io::parse_audio_format(output_format);
    if (!format) throw std::invalid_argument("输出格式需要 wav、flac、mp3 或 m4a");
    if (output.has_parent_path()) fs::create_directories(output.parent_path());
    if (*format == io::AudioFormat::M4a && io::write_pymss_m4a(output, interleaved, sample_rate, m4a_rate, m4a)) return;
    std::expected<void, std::string> written;
    const auto ch = static_cast<int>(mixed.size(0));
    if (*format == io::AudioFormat::Wav) {
        written = wav_bits == 32 ? io::write_float_wave_file(output, interleaved, sample_rate, ch)
                                 : io::write_pcm_wave_file(output, interleaved, sample_rate, ch, wav_bits);
    } else if (*format == io::AudioFormat::Flac && flac_bits == 24) {
        const auto pcm = (interleaved * 8388608).floor().clamp(-8388608, 8388607).to(torch::kInt32);
        written = io::encode_flac_pcm24_file(output, {pcm.data_ptr<std::int32_t>(), static_cast<std::size_t>(pcm.numel())},
                                             sample_rate, ch);
    } else {
        const auto pcm = (interleaved * 32768).floor().clamp(-32768, 32767).to(torch::kInt16);
        written = io::encode_pcm16_file(output, {pcm.data_ptr<std::int16_t>(), static_cast<std::size_t>(pcm.numel())},
                                        sample_rate, ch, *format, *format == io::AudioFormat::M4a ? m4a_rate : mp3_rate);
    }
    if (!written) throw std::runtime_error(written.error());
}
