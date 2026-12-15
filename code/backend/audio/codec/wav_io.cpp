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
    if (target_rate <= 0) throw std::invalid_argument("重采样目标采样率必须为正");
    if (buffer.sample_rate == target_rate || buffer.empty() || buffer.sample_rate <= 0) {
        buffer.sample_rate = target_rate;
        return;
    }
    const double ratio = static_cast<double>(buffer.sample_rate) / target_rate;
    const auto source_rate = static_cast<std::uint64_t>(buffer.sample_rate);
    const auto frames = static_cast<std::uint64_t>(buffer.mono.size());
    const auto out_count = static_cast<std::size_t>((frames / source_rate) * static_cast<std::uint64_t>(target_rate) +
                                                   ((frames % source_rate) * static_cast<std::uint64_t>(target_rate)) / source_rate);
    if (out_count == 0) {
        buffer.mono.clear();
        buffer.sample_rate = target_rate;
        return;
    }

    // Windowed-sinc anti-alias resampler. The cutoff is normalized to the
    // source Nyquist, so downsampling must move it to 0.95 / ratio and widen
    // the kernel enough to suppress images above the destination Nyquist.
    constexpr double kCutoff = 0.95;
    constexpr double kPi = 3.14159265358979323846;
    const double cutoff = std::min(1.0, kCutoff / std::max(1.0, ratio));
    const int taps = std::max(16, static_cast<int>(std::ceil(16.0 * std::max(1.0, ratio))));
    std::vector<float> out(out_count);
    const auto in_last = static_cast<double>(buffer.mono.size() - 1);
    for (std::size_t i = 0; i < out_count; ++i) {
        const double center = static_cast<double>(i) * ratio;
        const auto base = static_cast<long long>(std::floor(center));
        double acc = 0.0;
        double weight_sum = 0.0;
        for (int t = -taps + 1; t <= taps; ++t) {
            const long long index = base + t;
            if (index < 0 || index > static_cast<long long>(in_last)) continue;
            const double distance = center - static_cast<double>(index);
            const double x = distance * cutoff;
            const double sinc = std::abs(x) < 1e-9 ? 1.0 : std::sin(kPi * x) / (kPi * x);
            const double window = std::abs(distance) >= taps ? 0.0 : 0.5 + 0.5 * std::cos(kPi * distance / static_cast<double>(taps));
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
