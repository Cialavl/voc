module;
#include <torch/torch.h>

module voc.audio.resample.tensor;
import std;

namespace voc::audio {
namespace {
constexpr double kPi = 3.14159265358979323846;
}

// Default FFmpeg channel layouts for unlabelled input with one to eight channels.
torch::Tensor mix_decoded_channels(std::span<float> samples, int channels,
                                    unsigned channel_mask, bool stereo) {
    constexpr std::array<unsigned,9> layouts{0,4,3,11,263,55,63,1807,1599};
    if (channels <= 0 || samples.size() % channels != 0)
        throw std::invalid_argument("解码音频声道无效");
    auto mask = channel_mask;
    if (!mask && channels < static_cast<int>(layouts.size())) mask = layouts[channels];
    const auto input = torch::from_blob(samples.data(),{static_cast<std::int64_t>(samples.size()/channels),channels},torch::kFloat);
    if (std::popcount(mask) != channels || (mask & ~0x73fu) || (mask != 4 && (mask & 3) != 3)) {
        // Keep accepting unlabelled microphone arrays in the mono training and slicing paths.
        if (!stereo) return input.mean(1, true).t().contiguous();
        throw std::invalid_argument("无法确定多声道音频的扬声器布局");
    }
    constexpr float side = 1.f / std::numbers::sqrt2_v<float>;
    if (mask == 4) return stereo ? input.t().repeat({2,1})*side : input.t().clone();
    if (mask == 3) return stereo ? input.t().clone(torch::MemoryFormat::Contiguous) : input.mean(1,true).t()*std::numbers::sqrt2_v<float>;
    // FFmpeg retains floating-point headroom for mono. For an integer stereo
    // destination it scales the matrix by the largest absolute row sum.
    std::vector<float> coefficients;
    float left_sum = 0, right_sum = 0;
    for (unsigned pos=1; pos<=1024; pos<<=1) {
        if (!(mask & pos)) continue;
        float left=0, right=0, mono=0;
        switch (pos) {
        case 1: left=1; mono=side; break;
        case 2: right=1; mono=side; break;
        case 4: left=right=side; mono=1; break;
        case 8: break; // low-frequency effects
        case 16: case 512: left=side; mono=0.5f; break;
        case 32: case 1024: right=side; mono=0.5f; break;
        case 256: left=right=mono=0.5f; break;
        }
        left_sum+=left; right_sum+=right;
        if (stereo) { coefficients.push_back(left); coefficients.push_back(right); }
        else coefficients.push_back(mono);
    }
    auto matrix=torch::tensor(coefficients).reshape({channels,stereo ? 2 : 1});
    if (stereo) matrix.div_(std::max({1.f,left_sum,right_sum}));
    return torch::mm(input,matrix).t().contiguous();
}

// FFmpeg's default mono floating-point decoder resampling. The filter includes
// the input reflection and flush length used by libswresample.
torch::Tensor resample_decoder_mono(const torch::Tensor& samples, int rate, int target_rate) {
    if (rate <= 0 || target_rate <= 0) throw std::invalid_argument("invalid decoder sample rate");
    if (rate == target_rate) return samples;
    const double cutoff = std::min(1.0, 0.97 * target_rate / rate);
    const int taps = 2 * static_cast<int>(std::ceil(16.0 / cutoff));
    const int center = (taps - 1) / 2;
    const std::int64_t size = samples.numel();
    const auto output_count = [rate, target_rate](std::int64_t frames) {
        return (std::max<std::int64_t>(0, frames) * target_rate + rate - 1) / rate;
    };
    // At EOF the decoder mirrors half of its unconsumed input. The initial
    // reflection only becomes available after the filter has enough samples.
    std::int64_t buffered = size;
    if (size > taps) {
        const std::int64_t emitted = output_count(size - taps / 2);
        buffered -= emitted * rate / target_rate - center;
    }
    const std::int64_t padded = size + (std::min<std::int64_t>(buffered, taps) + 1) / 2;
    const std::int64_t count = padded > taps ? output_count(padded - taps / 2) : 0;
    auto output = torch::empty({count}, torch::kFloat32);
    if (count == 0) return output;

    const int phases = std::min(1024, target_rate / std::gcd(rate, target_rate));
    std::vector<double> filter(static_cast<std::size_t>(taps) * (phases + 1));
    for (int phase = 0; phase < phases; ++phase) {
        for (int tap = 0; tap < taps; ++tap) {
            const double distance = tap - center - static_cast<double>(phase) / phases;
            const double angle = std::numbers::pi * cutoff * distance;
            const double sinc = angle == 0.0 ? 1.0 : std::sin(angle) / angle;
            const double position = 2.0 * distance / taps;
            const double radius = std::sqrt(std::max(0.0, 1.0 - position * position));
            filter[static_cast<std::size_t>(phase) * taps + tap] =
                sinc * std::cyl_bessel_i(0.0, 9.0 * radius);
        }
    }
    const double gain = std::accumulate(filter.begin(), filter.begin() + taps, 0.0);
    for (double& coefficient : filter) coefficient /= gain;
    // Phase one is phase zero shifted by a sample, for rates whose reduced
    // ratio exceeds the default 1024-phase table.
    auto* wrap = filter.data() + static_cast<std::size_t>(phases) * taps;
    wrap[0] = filter[taps - 1];
    std::copy_n(filter.data(), taps - 1, wrap + 1);

    auto input = samples.to(torch::kCPU, torch::kFloat32).contiguous();
    const float* data = input.data_ptr<float>();
    float* dest = output.data_ptr<float>();
    for (std::int64_t i = 0; i < count; ++i) {
        const std::int64_t time = i * rate;
        const std::int64_t start = time / target_rate - center;
        const auto phase_time = (time % target_rate) * phases;
        const auto* weights = filter.data() + (phase_time / target_rate) * taps;
        const double fraction = static_cast<double>(phase_time % target_rate) / target_rate;
        double sample = 0.0;
        double next_sample = 0.0;
        for (int tap = 0; tap < taps; ++tap) {
            const std::int64_t index = std::abs(start + tap);
            const float value = data[index < size ? index : 2 * size - 1 - index];
            sample += value * weights[tap];
            if (fraction != 0.0) next_sample += value * weights[taps + tap];
        }
        dest[i] = static_cast<float>(fraction == 0.0 ? sample : std::lerp(sample, next_sample, fraction));
    }
    return output;
}


torch::Tensor resample_torchaudio(const torch::Tensor& wav, std::int64_t src_sr, std::int64_t dst_sr) {
    if (wav.dim() != 2 || wav.size(0) != 1) {
        throw std::invalid_argument("resample_torchaudio: 期望 [1,N] 单声道");
    }
    if (src_sr <= 0 || dst_sr <= 0) throw std::invalid_argument("重采样采样率必须为正");
    if (src_sr == dst_sr) {
        return wav.clone();
    }
    const std::int64_t gcd = std::gcd(src_sr, dst_sr);
    const std::int64_t orig = src_sr / gcd;
    const std::int64_t new_freq = dst_sr / gcd;
    constexpr double kLowpassWidth = 6.0;
    constexpr double kRolloff = 0.99;
    const double base_freq = static_cast<double>(std::min(orig, new_freq)) * kRolloff;
    const auto width = static_cast<std::int64_t>(std::ceil(kLowpassWidth * static_cast<double>(orig) / base_freq));

    // torchaudio's default Resample uses a double tap grid, but divides
    // integer phase indices in float32 before adding the grid.
    auto idx = torch::arange(-width, width + orig, torch::TensorOptions().dtype(torch::kFloat64))
                   .reshape({1, 1, -1}) /
               static_cast<double>(orig);
    auto t = torch::arange(0, -new_freq, -1).reshape({new_freq, 1, 1}) / new_freq +
             idx;
    t = t * base_freq;
    t = t.clamp(-kLowpassWidth, kLowpassWidth);
    auto window = torch::pow(torch::cos(t * kPi / kLowpassWidth / 2.0), 2.0);
    t = t * kPi;
    auto kernels = torch::where(t == 0.0, torch::ones_like(t), torch::sin(t) / t) *
                   (window * (base_freq / static_cast<double>(orig)));
    kernels = kernels.to(torch::kFloat32).contiguous();  // [new_freq, 1, width+orig]

    auto wave = wav.to(torch::kFloat32).contiguous();
    const std::int64_t length = wave.size(1);
    auto padded = torch::nn::functional::pad(
        wave, torch::nn::functional::PadFuncOptions({width, width + orig}));
    auto resampled = torch::conv1d(padded.unsqueeze(1), kernels, {}, /*stride=*/orig);  // [1,new_freq,Lout]
    resampled = resampled.transpose(1, 2).reshape({1, -1});
    const auto target = static_cast<std::int64_t>(
        std::ceil(static_cast<double>(new_freq) * static_cast<double>(length) / static_cast<double>(orig)));
    if (resampled.size(1) > target) {
        resampled = resampled.slice(1, 0, target);
    }
    return resampled.contiguous();
}
} // namespace voc::audio
