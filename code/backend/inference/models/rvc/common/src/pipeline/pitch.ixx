export module rvc.pipeline.pitch;
import std;

export extern "C++" {

namespace rvc::pipeline {

/// 复刻 infer/vc/pipeline.py::get_f0 的 uv 插值 + 半音移调 + mel coarse 转换。
inline std::pair<std::vector<std::int64_t>, std::vector<float>> f0_to_pitch(std::vector<float> f0, std::int64_t f0_up_key) {
    const std::size_t count = f0.size();
    std::vector<std::int64_t> voiced;
    for (std::size_t i = 0; i < count; ++i) {
        if (f0[i] != 0.0F) {
            voiced.push_back(static_cast<std::int64_t>(i));
        }
    }
    if (!voiced.empty() && voiced.size() != count) {
        for (std::size_t i = 0; i < count; ++i) {
            if (f0[i] != 0.0F) {
                continue;
            }
            // 线性插值（与 np.interp 相同：边界外取端点值）
            auto it = std::lower_bound(voiced.begin(), voiced.end(), static_cast<std::int64_t>(i));
            if (it == voiced.begin()) {
                f0[i] = f0[static_cast<std::size_t>(voiced.front())];
            } else if (it == voiced.end()) {
                f0[i] = f0[static_cast<std::size_t>(voiced.back())];
            } else {
                const auto right = static_cast<std::size_t>(*it);
                const auto left = static_cast<std::size_t>(*(it - 1));
                const double ratio = static_cast<double>(i - left) / static_cast<double>(right - left);
                f0[i] = static_cast<float>(f0[left] + (static_cast<double>(f0[right]) - f0[left]) * ratio);
            }
        }
    }
    const double factor = std::pow(2.0, static_cast<double>(f0_up_key) / 12.0);
    constexpr double f0_min = 50.0;
    constexpr double f0_max = 1100.0;
    const double f0_mel_min = 1127.0 * std::log(1.0 + f0_min / 700.0);
    const double f0_mel_max = 1127.0 * std::log(1.0 + f0_max / 700.0);
    std::vector<std::int64_t> coarse(count);
    std::vector<float> fine(count);
    for (std::size_t i = 0; i < count; ++i) {
        const double shifted = static_cast<double>(f0[i]) * factor;
        fine[i] = static_cast<float>(shifted);
        double mel = 1127.0 * std::log(1.0 + shifted / 700.0);
        if (mel > 0.0) {
            mel = (mel - f0_mel_min) * 254.0 / (f0_mel_max - f0_mel_min) + 1.0;
        }
        mel = std::clamp(mel, 1.0, 255.0);
        coarse[i] = static_cast<std::int64_t>(std::nearbyint(mel));
    }
    return {coarse, fine};
}

}  // namespace rvc::pipeline

}
