module;
#include <torch/types.h>

export module rvc.models.vr_dsp;
import std;

export extern "C++" {

namespace rvc::models::vr {

// scipy.signal.resample_poly uses a zero-phase Kaiser FIR with ten taps per phase.
inline torch::Tensor polyphase(const torch::Tensor& stereo, int from, int to) {
    const int divisor = std::gcd(from, to), up = to / divisor, down = from / divisor;
    const int scale = std::max(up, down), half = 10 * scale;
    std::vector<double> taps(2 * half + 1);
    double sum = 0;
    for (int i = -half; i <= half; ++i) {
        const double x = static_cast<double>(i) / half;
        const double angle = std::numbers::pi * i / scale;
        const double tap = (i ? std::sin(angle) / angle : 1.) *
            std::cyl_bessel_i(0., 5. * std::sqrt(std::max(0., 1. - x*x)));
        taps[i + half] = tap;
        sum += tap;
    }
    std::vector<float> filter(taps.size());
    std::transform(taps.begin(), taps.end(), filter.begin(),
                   [=](double tap) { return static_cast<float>(tap / sum) * up; });
    auto cpu = stereo.to(torch::kCPU, torch::kFloat32).contiguous();
    const auto frames = cpu.size(1), count = (frames * up + down - 1) / down;
    auto output = torch::empty({cpu.size(0), count}, cpu.options());
    for (std::int64_t c = 0; c < cpu.size(0); ++c) {
        const float* src = cpu.data_ptr<float>() + c * frames;
        float* dst = output.data_ptr<float>() + c * count;
        for (std::int64_t i = 0; i < count; ++i) {
            const auto center = i * down;
            const auto first = std::max<std::int64_t>(0, (center - half + up - 1) / up);
            const auto last = std::min<std::int64_t>(frames - 1, (center + half) / up);
            float value = 0;
            for (auto j = first; j <= last; ++j) value += src[j] * filter[center - j * up + half];
            dst[i] = value;
        }
    }
    return output.to(stereo.device());
}

// PyMSS normalizes the complex64 magnitude on the host before rounding its
// model input to fp16. One ulp at this point can change the rounded mask.
inline torch::Tensor normalized_magnitude(const torch::Tensor& spec, float* original_peak = nullptr) {
    auto cpu = spec.to(torch::kCPU).contiguous();
    auto result = torch::empty(cpu.sizes(), cpu.options().dtype(torch::kFloat32));
    const auto* input = cpu.data_ptr<c10::complex<float>>();
    auto* output = result.data_ptr<float>();
    float peak = 0;
    for (std::int64_t i = 0; i < cpu.numel(); ++i) {
        const float real = std::abs(input[i].real()), imag = std::abs(input[i].imag());
        const float large = std::max(real, imag);
        const float ratio = large > 0 ? std::min(real, imag) / large : 0;
        output[i] = large * std::sqrt(std::fma(ratio, ratio, 1.f));
        peak = std::max(peak, output[i]);
    }
    if (original_peak) *original_peak = peak;
    if (peak > 0) {
        for (std::int64_t i = 0; i < cpu.numel(); ++i) output[i] /= peak;
    }
    return result.to(spec.device());
}

}  // namespace rvc::models::vr

}
