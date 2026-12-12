module;

#include <cmath>
#include <cstdint>

module tvlib.runtime;
import std;
import voc.audio.wav;
import tvlib.detail;
import tvlib.support;

extern "C++" {
namespace tvlib::detail::audio {
std::int64_t trim_tail(const float* samples, std::int64_t count, int sample_rate) {
    const int win = sample_rate / 100;          // 10ms 一帧
    const std::int64_t frames = count / win;
    if (frames < 10) return count;

    std::vector<float> rms(static_cast<std::size_t>(frames));
    float peak = 0.0f;
    for (std::int64_t i = 0; i < frames; ++i) {
        double sum = 0.0;
        for (int j = 0; j < win; ++j) {
            const double v = samples[i * win + j];
            sum += v * v;
        }
        rms[static_cast<std::size_t>(i)] = static_cast<float>(std::sqrt(sum / win));
        peak = std::max(peak, rms[static_cast<std::size_t>(i)]);
    }

    const float threshold = std::max(1e-4f, 0.02f * peak);
    std::int64_t last = frames - 1;
    while (last > 0 && rms[static_cast<std::size_t>(last)] < threshold) --last;

    const std::int64_t end = (last + 1) * win + static_cast<std::int64_t>(0.3 * sample_rate);
    return end < count ? end : count;
}

void write_wav(const std::string& path, const float* samples, std::int64_t count, int sample_rate) {
    if (count < 0) throw std::invalid_argument("WAV 采样数量无效");
    voc::audio::write_wav_pcm16(to_path(path), {samples, static_cast<std::size_t>(count)}, sample_rate);
}

} // namespace tvlib::detail::audio
} // extern "C++"
