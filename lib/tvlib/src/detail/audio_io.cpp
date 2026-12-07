#include "detail/audio_io.h"

#include "support/fsutil.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace tvlib::detail::audio {
namespace {

template <typename T>
void put(std::ofstream& f, T value) {
    f.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

} // namespace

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
    std::ofstream f(to_path(path), std::ios::binary);
    if (!f) throw std::runtime_error("无法写入 " + path);

    const auto data_bytes = static_cast<std::uint32_t>(count * 2);
    f.write("RIFF", 4); put<std::uint32_t>(f, 36 + data_bytes); f.write("WAVE", 4);
    f.write("fmt ", 4); put<std::uint32_t>(f, 16);
    put<std::uint16_t>(f, 1);                                   // PCM
    put<std::uint16_t>(f, 1);                                   // 单声道
    put<std::uint32_t>(f, static_cast<std::uint32_t>(sample_rate));
    put<std::uint32_t>(f, static_cast<std::uint32_t>(sample_rate * 2));
    put<std::uint16_t>(f, 2);                                   // block align
    put<std::uint16_t>(f, 16);                                  // bits
    f.write("data", 4); put<std::uint32_t>(f, data_bytes);

    std::vector<std::int16_t> pcm(static_cast<std::size_t>(count));
    for (std::int64_t i = 0; i < count; ++i)
        pcm[static_cast<std::size_t>(i)] =
            static_cast<std::int16_t>(std::lrintf(std::clamp(samples[i], -1.0f, 1.0f) * 32767.0f));
    f.write(reinterpret_cast<const char*>(pcm.data()), static_cast<std::streamsize>(count) * 2);
}

} // namespace tvlib::detail::audio
