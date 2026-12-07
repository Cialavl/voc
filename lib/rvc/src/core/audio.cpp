#include "rvc/core/audio.hpp"
#include "rvc/core/decoder_resample.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace rvc::core {
namespace {

// scipy.signal.butter(5, 48, btype="high", fs=16000) 的 b/a，
// 以及 scipy.signal.lfilter_zi(b, a)。运行时不需要 scipy。
constexpr double kHighpassB[6] = {
    0.9699606451838447, -4.849803225919223, 9.699606451838447,
    -9.699606451838447, 4.849803225919223, -0.9699606451838447,
};
constexpr double kHighpassA[6] = {
    1.0, -4.939001819168364, 9.757863526739543,
    -9.639544849413458, 4.761506797356209, -0.9408236532054606,
};
constexpr double kHighpassZi[5] = {
    -0.9699604796995847, 3.8798419288925783, -5.819762908173043,
    3.879841948472456, -0.9699604894923387,
};

uint16_t read_u16(const std::vector<uint8_t>& bytes, size_t offset) {
    return static_cast<uint16_t>(bytes[offset] | (bytes[offset + 1] << 8));
}

uint32_t read_u32(const std::vector<uint8_t>& bytes, size_t offset) {
    uint32_t value = 0;
    std::memcpy(&value, bytes.data() + offset, 4);
    return value;
}

std::string path_text(const std::filesystem::path& path) {
    const auto text = path.u8string();
    return {reinterpret_cast<const char*>(text.data()), text.size()};
}

std::vector<uint8_t> read_file(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        throw std::runtime_error("cannot open " + path_text(path));
    }
    const auto size = static_cast<size_t>(stream.tellg());
    stream.seekg(0);
    std::vector<uint8_t> bytes(size);
    if (size > 0) {
        stream.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size));
    }
    return bytes;
}

// scipy.signal.lfilter 的 direct form II transposed，带初始状态 zi。
// order = 系数个数（len(b) = len(a)），state 长度 = order - 1。
std::vector<double> lfilter(const double* b, const double* a, size_t order,
                            const std::vector<double>& x, std::vector<double>& state) {
    const size_t state_size = order - 1;
    std::vector<double> y(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        const double input = x[i];
        const double output = b[0] * input + state[0];
        for (size_t j = 0; j + 1 < state_size; ++j) {
            state[j] = b[j + 1] * input - a[j + 1] * output + state[j + 1];
        }
        state[state_size - 1] = b[order - 1] * input - a[order - 1] * output;
        y[i] = output;
    }
    return y;
}

std::vector<double> odd_extension(const std::vector<double>& x, size_t pad) {
    if (x.size() <= pad) {
        return x;
    }
    std::vector<double> out;
    out.reserve(x.size() + 2 * pad);
    for (size_t i = pad; i > 0; --i) {
        out.push_back(2.0 * x[0] - x[i]);
    }
    out.insert(out.end(), x.begin(), x.end());
    for (size_t i = 0; i < pad; ++i) {
        out.push_back(2.0 * x.back() - x[x.size() - 2 - i]);
    }
    return out;
}

}  // namespace

static std::expected<Audio, std::string> load_wav_impl(const std::filesystem::path& path, bool preserve_channels) {
    try {
        const auto bytes = read_file(path);
        if (bytes.size() < 12 || std::memcmp(bytes.data(), "RIFF", 4) != 0 ||
            std::memcmp(bytes.data() + 8, "WAVE", 4) != 0) {
            return std::unexpected("not a RIFF/WAVE file: " + path_text(path));
        }
        uint16_t audio_format = 0;
        uint16_t channels = 0;
        uint32_t sample_rate = 0;
        uint16_t bits = 0;
        size_t data_offset = 0;
        size_t data_size = 0;
        size_t offset = 12;
        while (offset + 8 <= bytes.size()) {
            const char* id = reinterpret_cast<const char*>(bytes.data() + offset);
            const uint32_t chunk_size = read_u32(bytes, offset + 4);
            const size_t body = offset + 8;
            if (std::memcmp(id, "fmt ", 4) == 0 && body + 16 <= bytes.size()) {
                audio_format = read_u16(bytes, body);
                channels = read_u16(bytes, body + 2);
                sample_rate = read_u32(bytes, body + 4);
                bits = read_u16(bytes, body + 14);
                if (audio_format == 0xFFFE && body + 26 <= bytes.size()) {
                    // WAVE_FORMAT_EXTENSIBLE：子格式 GUID 前 2 字节是真实 format tag
                    audio_format = read_u16(bytes, body + 24);
                }
            } else if (std::memcmp(id, "data", 4) == 0) {
                data_offset = body;
                data_size = std::min<size_t>(chunk_size, bytes.size() - body);
            }
            offset = body + chunk_size + (chunk_size & 1u);
        }
        if (channels == 0 || sample_rate == 0 || data_size == 0) {
            return std::unexpected("WAV missing fmt/data: " + path_text(path));
        }
        const int bytes_per_sample = bits / 8;
        if (bytes_per_sample <= 0) {
            return std::unexpected("unsupported WAV bit depth");
        }
        const size_t frames = data_size / static_cast<size_t>(bytes_per_sample * channels);
        std::vector<float> samples(preserve_channels ? frames * channels : frames, 0.0f);
        for (size_t frame = 0; frame < frames; ++frame) {
            double sum = 0.0;
            for (uint16_t channel = 0; channel < channels; ++channel) {
                const size_t pos = data_offset + (frame * channels + channel) * bytes_per_sample;
                double value = 0.0;
                if (audio_format == 3) {  // IEEE float
                    if (bits == 32) {
                        float sample = 0.0f;
                        std::memcpy(&sample, bytes.data() + pos, 4);
                        value = sample;
                    } else if (bits == 64) {
                        double sample = 0.0;
                        std::memcpy(&sample, bytes.data() + pos, 8);
                        value = sample;
                    }
                } else {  // PCM int
                    if (bits == 16) {
                        int16_t sample = 0;
                        std::memcpy(&sample, bytes.data() + pos, 2);
                        value = static_cast<double>(sample) / 32768.0;
                    } else if (bits == 24) {
                        int32_t sample = static_cast<int32_t>(bytes[pos]) |
                                         (static_cast<int32_t>(bytes[pos + 1]) << 8) |
                                         (static_cast<int32_t>(bytes[pos + 2]) << 16);
                        if (sample & 0x800000) {
                            sample |= ~0xFFFFFF;
                        }
                        value = static_cast<double>(sample) / 8388608.0;
                    } else if (bits == 32) {
                        int32_t sample = 0;
                        std::memcpy(&sample, bytes.data() + pos, 4);
                        value = static_cast<double>(sample) / 2147483648.0;
                    } else {
                        return std::unexpected("unsupported PCM bit depth");
                    }
                }
                sum += value;
                if (preserve_channels) samples[frame * channels + channel] = static_cast<float>(value);
            }
            if (!preserve_channels) samples[frame] = static_cast<float>(sum / channels);
        }
        Audio audio;
        audio.sample_rate = static_cast<int>(sample_rate);
        audio.samples = torch::from_blob(samples.data(), {static_cast<int64_t>(samples.size())},
                                         torch::kFloat32)
                            .clone();
        if (preserve_channels) audio.samples = audio.samples.reshape({static_cast<int64_t>(frames), channels}).transpose(0, 1);
        return audio;
    } catch (const std::exception& error) {
        return std::unexpected(std::string{"failed to load WAV: "} + error.what());
    }
}

std::expected<Audio, std::string> load_wav(const std::filesystem::path& path) {
    return load_wav_impl(path, false);
}

std::expected<Audio, std::string> load_wav_channels(const std::filesystem::path& path) {
    return load_wav_impl(path, true);
}

torch::Tensor normalize_input_peak(const torch::Tensor& samples, double ceiling) {
    auto values = samples.detach().to(torch::kFloat32).contiguous();
    if (values.numel() == 0) {
        return values;
    }
    const double peak = values.abs().max().item<double>();
    if (!(peak > 0.0)) {
        return values;
    }
    // 与官方一致：audio_max = max(|x|) / 0.95；只有 audio_max > 1 时才衰减。
    const double audio_max = peak / ceiling;
    if (!(audio_max > 1.0)) {
        return values;
    }
    return values / audio_max;
}

torch::Tensor pcm16_quantize_like_python(const torch::Tensor& samples) {
    const auto values = samples.detach().to(torch::kCPU).to(torch::kFloat32).contiguous();
    const int64_t count = values.numel();
    auto result = torch::empty({count}, torch::TensorOptions().dtype(torch::kInt16));
    if (count == 0) {
        return result;
    }
    const auto* data = values.data_ptr<float>();
    auto* out = result.data_ptr<int16_t>();

    double peak = 0.0;
    for (int64_t i = 0; i < count; ++i) {
        const double magnitude = std::fabs(static_cast<double>(data[i]));
        if (magnitude > peak) {
            peak = magnitude;
        }
    }
    // 官方 pipeline.py:402-406：audio_max = max(|x|)/0.99；>1 时 max_int16 /= audio_max；
    // 然后 (x * max_int16).astype(np.int16)（向零截断）。缩放后数值必在 int16 范围内，
    // 这里再加 isfinite/clamp 只是防御 NaN/Inf 输入。
    const double audio_max = peak / 0.99;
    double max_int16 = 32768.0;
    if (audio_max > 1.0) {
        max_int16 /= audio_max;
    }
    for (int64_t i = 0; i < count; ++i) {
        const double scaled = static_cast<double>(data[i]) * max_int16;
        int16_t quantized = 0;
        if (std::isfinite(scaled)) {
            quantized = static_cast<int16_t>(std::clamp(scaled, -32768.0, 32767.0));
        }
        out[i] = quantized;
    }
    return result;
}

std::expected<void, std::string> save_wav_pcm16(const std::filesystem::path& path,
                                                const torch::Tensor& samples,
                                                int sample_rate) {
    try {
        const auto quantized = pcm16_quantize_like_python(samples);
        const int64_t count = quantized.numel();
        std::vector<int16_t> pcm(static_cast<size_t>(count));
        if (count > 0) {
            std::memcpy(pcm.data(), quantized.data_ptr<int16_t>(),
                        sizeof(int16_t) * static_cast<size_t>(count));
        }
        const uint32_t data_bytes = static_cast<uint32_t>(pcm.size() * sizeof(int16_t));
        std::ofstream stream(path, std::ios::binary);
        if (!stream) {
            return std::unexpected("cannot write " + path_text(path));
        }
        auto write_u16 = [&stream](uint16_t value) { stream.write(reinterpret_cast<const char*>(&value), 2); };
        auto write_u32 = [&stream](uint32_t value) { stream.write(reinterpret_cast<const char*>(&value), 4); };
        stream.write("RIFF", 4);
        write_u32(36 + data_bytes);
        stream.write("WAVE", 4);
        stream.write("fmt ", 4);
        write_u32(16);
        write_u16(1);
        write_u16(1);
        write_u32(static_cast<uint32_t>(sample_rate));
        write_u32(static_cast<uint32_t>(sample_rate) * 2);
        write_u16(2);
        write_u16(16);
        stream.write("data", 4);
        write_u32(data_bytes);
        stream.write(reinterpret_cast<const char*>(pcm.data()), static_cast<std::streamsize>(data_bytes));
        return {};
    } catch (const std::exception& error) {
        return std::unexpected(std::string{"failed to save WAV: "} + error.what());
    }
}

std::expected<Audio, std::string> resample_inference_input(const Audio& audio) {
    constexpr int target_rate = 16000;
    const int rate = audio.sample_rate;
    if (rate <= 0) return std::unexpected("输入音频采样率必须为正数");
    if (rate == target_rate) return audio;
    try {
        return Audio{target_rate, resample_decoder_mono(audio.samples, rate, target_rate)};
    } catch (const std::exception& error) {
        return std::unexpected(std::string{"输入音频重采样失败："} + error.what());
    }
}

std::expected<Audio, std::string> resample(const Audio& audio, int target_sample_rate) {
    try {
        if (audio.sample_rate == target_sample_rate || audio.samples.numel() == 0) {
            return audio;
        }
        const auto input = audio.samples.contiguous().to(torch::kFloat64).cpu();
        const auto* in = input.data_ptr<double>();
        const int64_t in_count = input.numel();
        const int64_t out_count =
            static_cast<int64_t>(std::ceil(static_cast<double>(in_count) * target_sample_rate / audio.sample_rate));
        const double ratio = static_cast<double>(target_sample_rate) / audio.sample_rate;
        const double cutoff = 0.95 * std::min(1.0, ratio);
        constexpr int kRadius = 16;
        std::vector<float> out(static_cast<size_t>(out_count), 0.0f);
        for (int64_t i = 0; i < out_count; ++i) {
            const double center = static_cast<double>(i) / ratio;
            const int64_t first = static_cast<int64_t>(std::floor(center)) - kRadius + 1;
            double sum = 0.0;
            for (int64_t j = first; j < first + 2 * kRadius; ++j) {
                if (j < 0 || j >= in_count) {
                    continue;
                }
                const double distance = center - static_cast<double>(j);
                const double arg = distance * cutoff;
                const double sinc = (std::abs(arg) < 1e-12) ? 1.0 : std::sin(M_PI * arg) / (M_PI * arg);
                const double window_arg = distance / kRadius;  // Blackman
                const double window = (std::abs(window_arg) >= 1.0)
                                          ? 0.0
                                          : 0.42 + 0.5 * std::cos(M_PI * window_arg) +
                                                0.08 * std::cos(2.0 * M_PI * window_arg);
                sum += in[j] * sinc * window;
            }
            out[static_cast<size_t>(i)] = static_cast<float>(sum * cutoff);
        }
        Audio result;
        result.sample_rate = target_sample_rate;
        result.samples = torch::from_blob(out.data(), {out_count}, torch::kFloat32).clone();
        return result;
    } catch (const std::exception& error) {
        return std::unexpected(std::string{"resample failed: "} + error.what());
    }
}

torch::Tensor highpass_48hz(const torch::Tensor& samples) {
    const auto input = samples.detach().to(torch::kCPU).to(torch::kFloat64).contiguous();
    const auto* data = input.data_ptr<double>();
    const size_t count = static_cast<size_t>(input.numel());
    std::vector<double> x(data, data + count);
    constexpr size_t kOrder = 5;
    constexpr size_t kPad = 18;  // 3 * max(len(a), len(b))
    const auto extended = odd_extension(x, kPad);
    std::vector<double> state0(kHighpassZi, kHighpassZi + kOrder);
    for (auto& value : state0) {
        value *= extended.front();
    }
    auto forward = lfilter(kHighpassB, kHighpassA, kOrder + 1, extended, state0);
    std::reverse(forward.begin(), forward.end());
    std::vector<double> state1(kHighpassZi, kHighpassZi + kOrder);
    for (auto& value : state1) {
        value *= forward.front();
    }
    auto backward = lfilter(kHighpassB, kHighpassA, kOrder + 1, forward, state1);
    std::reverse(backward.begin(), backward.end());
    std::vector<float> out(count);
    for (size_t i = 0; i < count; ++i) {
        out[i] = static_cast<float>(backward[i + kPad]);
    }
    return torch::from_blob(out.data(), {static_cast<int64_t>(count)}, torch::kFloat32).clone();
}

std::vector<float> to_vector(const torch::Tensor& tensor) {
    const auto cpu = tensor.detach().to(torch::kCPU).to(torch::kFloat32).contiguous();
    const auto* data = cpu.data_ptr<float>();
    return std::vector<float>(data, data + cpu.numel());
}

torch::Tensor from_vector(const std::vector<float>& values, int64_t) {
    return torch::from_blob(const_cast<float*>(values.data()), {static_cast<int64_t>(values.size())},
                            torch::kFloat32)
        .clone();
}

}  // namespace rvc::core
