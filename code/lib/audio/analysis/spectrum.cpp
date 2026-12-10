#include "lib/audio/analysis/spectrum.h"
#include <algorithm>
#include <cmath>

namespace voc::audio {
static void fft_radix2(std::vector<float> &re, std::vector<float> &im) {
    const int n = static_cast<int>(re.size());
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1)
            j ^= bit;
        j ^= bit;
        if (i < j) {
            std::swap(re[static_cast<std::size_t>(i)], re[static_cast<std::size_t>(j)]);
            std::swap(im[static_cast<std::size_t>(i)], im[static_cast<std::size_t>(j)]);
        }
    }
    const double pi = 3.14159265358979323846;
    for (int len = 2; len <= n; len <<= 1) {
        const double angle = -2.0 * pi / len;
        const float wr = static_cast<float>(std::cos(angle));
        const float wi = static_cast<float>(std::sin(angle));
        for (int i = 0; i < n; i += len) {
            float cur_r = 1.0f, cur_i = 0.0f;
            for (int k = 0; k < len / 2; ++k) {
                const std::size_t a = static_cast<std::size_t>(i + k);
                const std::size_t b = static_cast<std::size_t>(i + k + len / 2);
                const float tr = re[b] * cur_r - im[b] * cur_i;
                const float ti = re[b] * cur_i + im[b] * cur_r;
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
                const float next_r = cur_r * wr - cur_i * wi;
                cur_i = cur_r * wi + cur_i * wr;
                cur_r = next_r;
            }
        }
    }
}

void build_spectrum(const std::vector<float> &samples, int sample_rate, std::vector<float> &out, int &columns,
                    int bands, std::stop_token stop) {
    bands = std::clamp(bands, 1, 63);
    constexpr int kWindow = 1024;
    constexpr int kHop = 1024;
    columns = samples.empty() ? 0 : static_cast<int>((samples.size() + kHop - 1) / kHop);
    out.assign(static_cast<std::size_t>(columns) * static_cast<std::size_t>(bands), 0.0f);
    if (columns == 0)
        return;
    std::vector<float> window(kWindow);
    for (int i = 0; i < kWindow; ++i)
        window[static_cast<std::size_t>(i)] =
            0.5f - 0.5f * std::cos(2.0f * 3.14159265358979323846f * i / (kWindow - 1));
    const double nyquist = std::max(1000.0, sample_rate * 0.5);
    double edges[64];
    for (int b = 0; b <= bands && b < 64; ++b) {
        const double t = static_cast<double>(b) / bands;
        edges[b] = 40.0 * std::pow(nyquist / 40.0, t);
    }
    std::vector<float> re(kWindow), im(kWindow);
    for (int col = 0; col < columns; ++col) {
        if (stop.stop_requested())
            return;
        const std::size_t start = static_cast<std::size_t>(col) * kHop;
        for (int i = 0; i < kWindow; ++i) {
            const std::size_t index = start + static_cast<std::size_t>(i);
            re[static_cast<std::size_t>(i)] =
                index < samples.size() ? samples[index] * window[static_cast<std::size_t>(i)] : 0.0f;
            im[static_cast<std::size_t>(i)] = 0.0f;
        }
        fft_radix2(re, im);
        for (int b = 0; b < bands; ++b) {
            const double f0 = edges[b];
            const double f1 = edges[b + 1];
            const int k0 = std::max(1, static_cast<int>(f0 / sample_rate * kWindow));
            const int k1 = std::max(k0 + 1, static_cast<int>(f1 / sample_rate * kWindow));
            float peak = 0.0f;
            for (int k = k0; k <= k1 && k < kWindow / 2; ++k) {
                const float mag = std::sqrt(re[static_cast<std::size_t>(k)] * re[static_cast<std::size_t>(k)] +
                                            im[static_cast<std::size_t>(k)] * im[static_cast<std::size_t>(k)]);
                peak = std::max(peak, mag);
            }
            const float db = 20.0f * std::log10(std::max(1e-6f, peak / (kWindow * 0.5f)));
            out[static_cast<std::size_t>(col) * static_cast<std::size_t>(bands) + static_cast<std::size_t>(b)] =
                std::clamp((db + 72.0f) / 72.0f, 0.0f, 1.0f);
        }
    }
}

} // namespace voc::audio
