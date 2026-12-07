#pragma once

#include <torch/types.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace rvc::core {

// FFmpeg's default mono floating-point decoder resampling. The filter includes
// the input reflection and flush length used by libswresample.
inline torch::Tensor resample_decoder_mono(const torch::Tensor& samples, int rate, int target_rate) {
    if (rate <= 0 || target_rate <= 0) throw std::invalid_argument("invalid decoder sample rate");
    if (rate == target_rate) return samples;
    const double cutoff = std::min(1.0, 0.97 * target_rate / rate);
    const int taps = 2 * static_cast<int>(std::ceil(16.0 / cutoff));
    const int center = (taps - 1) / 2;
    const int64_t size = samples.numel();
    const auto output_count = [rate, target_rate](int64_t frames) {
        return (std::max<int64_t>(0, frames) * target_rate + rate - 1) / rate;
    };
    // At EOF the decoder mirrors half of its unconsumed input. The initial
    // reflection only becomes available after the filter has enough samples.
    int64_t buffered = size;
    if (size > taps) {
        const int64_t emitted = output_count(size - taps / 2);
        buffered -= emitted * rate / target_rate - center;
    }
    const int64_t padded = size + (std::min<int64_t>(buffered, taps) + 1) / 2;
    const int64_t count = padded > taps ? output_count(padded - taps / 2) : 0;
    auto output = torch::empty({count}, torch::kFloat32);
    if (count == 0) return output;

    const int phases = std::min(1024, target_rate / std::gcd(rate, target_rate));
    std::vector<double> filter(static_cast<size_t>(taps) * (phases + 1));
    for (int phase = 0; phase < phases; ++phase) {
        for (int tap = 0; tap < taps; ++tap) {
            const double distance = tap - center - static_cast<double>(phase) / phases;
            const double angle = std::numbers::pi * cutoff * distance;
            const double sinc = angle == 0.0 ? 1.0 : std::sin(angle) / angle;
            const double position = 2.0 * distance / taps;
            const double radius = std::sqrt(std::max(0.0, 1.0 - position * position));
            filter[static_cast<size_t>(phase) * taps + tap] =
                sinc * std::cyl_bessel_i(0.0, 9.0 * radius);
        }
    }
    const double gain = std::accumulate(filter.begin(), filter.begin() + taps, 0.0);
    for (double& coefficient : filter) coefficient /= gain;
    // Phase one is phase zero shifted by a sample, for rates whose reduced
    // ratio exceeds the default 1024-phase table.
    auto* wrap = filter.data() + static_cast<size_t>(phases) * taps;
    wrap[0] = filter[taps - 1];
    std::copy_n(filter.data(), taps - 1, wrap + 1);

    auto input = samples.to(torch::kCPU, torch::kFloat32).contiguous();
    const float* data = input.data_ptr<float>();
    float* dest = output.data_ptr<float>();
    for (int64_t i = 0; i < count; ++i) {
        const int64_t time = i * rate;
        const int64_t start = time / target_rate - center;
        const auto phase_time = (time % target_rate) * phases;
        const auto* weights = filter.data() + (phase_time / target_rate) * taps;
        const double fraction = static_cast<double>(phase_time % target_rate) / target_rate;
        double sample = 0.0;
        double next_sample = 0.0;
        for (int tap = 0; tap < taps; ++tap) {
            const int64_t index = std::abs(start + tap);
            const float value = data[index < size ? index : 2 * size - 1 - index];
            sample += value * weights[tap];
            if (fraction != 0.0) next_sample += value * weights[taps + tap];
        }
        dest[i] = static_cast<float>(fraction == 0.0 ? sample : std::lerp(sample, next_sample, fraction));
    }
    return output;
}

}  // namespace rvc::core
