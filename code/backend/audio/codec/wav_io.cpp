module voc.audio.codec;
import std;
import voc.audio.wav;
import voc.foundation.paths;

extern "C++" {
namespace voc::vocsp {
AudioBuffer read_wav(const std::string& utf8_path) {
    try {
        auto wav = audio::read_wav_mono(to_path(utf8_path));
        return {wav.header.sample_rate, std::move(wav.samples)};
    } catch (const std::runtime_error& error) {
        throw std::runtime_error(std::format("{}：{}", error.what(), utf8_path));
    }
}

void write_wav(const std::string& utf8_path, const std::vector<float>& mono, int sample_rate) {
    audio::write_wav_pcm16(to_path(utf8_path), mono, sample_rate);
}

void resample_sinc(AudioBuffer& buffer, int target_rate) {
    if (buffer.sample_rate == target_rate || buffer.empty() || buffer.sample_rate <= 0) {
        buffer.sample_rate = target_rate;
        return;
    }
    const double ratio = static_cast<double>(buffer.sample_rate) / target_rate;
    const auto out_count = static_cast<std::size_t>(static_cast<double>(buffer.mono.size()) / ratio);
    if (out_count == 0) {
        buffer.mono.clear();
        buffer.sample_rate = target_rate;
        return;
    }

    // 16 抽头窗口 sinc，截止频率取目标奈奎斯特的 0.95，降采样时相当于前置低通
    constexpr int kTaps = 16;
    constexpr double kCutoff = 0.95;
    std::vector<float> out(out_count);
    const auto in_last = static_cast<double>(buffer.mono.size() - 1);
    for (std::size_t i = 0; i < out_count; ++i) {
        const double center = static_cast<double>(i) * ratio;
        const auto base = static_cast<long long>(std::floor(center));
        double acc = 0.0;
        double weight_sum = 0.0;
        for (int t = -kTaps + 1; t <= kTaps; ++t) {
            const long long index = base + t;
            if (index < 0 || index > static_cast<long long>(in_last)) continue;
            const double distance = center - static_cast<double>(index);
            const double x = distance * std::min(1.0, kCutoff);
            const double sinc = std::abs(x) < 1e-9 ? 1.0 : std::sin(3.14159265358979 * x) / (3.14159265358979 * x);
            const double window = 0.5 + 0.5 * std::cos(3.14159265358979 * distance / static_cast<double>(kTaps));
            const double weight = sinc * window;
            acc += weight * static_cast<double>(buffer.mono[static_cast<std::size_t>(index)]);
            weight_sum += weight;
        }
        out[i] = weight_sum > 0.0 ? static_cast<float>(acc / weight_sum) : 0.0f;
    }
    buffer.mono = std::move(out);
    buffer.sample_rate = target_rate;
}

void resample_linear(AudioBuffer& buffer, int target_rate) {
    if (buffer.sample_rate == target_rate || buffer.empty() || buffer.sample_rate <= 0) {
        buffer.sample_rate = target_rate;
        return;
    }
    const double ratio = static_cast<double>(buffer.sample_rate) / target_rate;
    const auto out_count = static_cast<std::size_t>(static_cast<double>(buffer.mono.size()) / ratio);
    std::vector<float> out(out_count);
    const double last = static_cast<double>(buffer.mono.size() - 1);
    for (std::size_t i = 0; i < out_count; ++i) {
        const double src = static_cast<double>(i) * ratio;
        const auto i0 = static_cast<std::size_t>(src);
        const auto i1 = std::min(i0 + 1, buffer.mono.size() - 1);
        const double frac = std::min(src - static_cast<double>(i0), last - static_cast<double>(i0));
        out[i] = static_cast<float>(buffer.mono[i0] * (1.0 - frac) + buffer.mono[i1] * frac);
    }
    buffer.mono = std::move(out);
    buffer.sample_rate = target_rate;
}

} // namespace voc::vocsp
} // extern "C++"
