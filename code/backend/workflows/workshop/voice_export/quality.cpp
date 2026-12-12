#include <cmath>
#include <cstddef>

import std;
import voc.workshop;

namespace voc::vocsp {
namespace {

constexpr double kFloor = 1e-12;

double to_db(double ratio) { return 20.0 * std::log10(std::max(ratio, kFloor)); }

} // namespace

QualityReport measure_quality(const std::vector<float>& mono, int sample_rate, const QualityOptions& options) {
    QualityReport report;
    if (mono.empty() || sample_rate <= 0) {
        report.ok = false;
        report.reason = "空片段";
        return report;
    }

    double sum = 0.0;
    double sum_sq = 0.0;
    std::size_t clipped = 0;
    for (const float v : mono) {
        const double x = v;
        sum += x;
        sum_sq += x * x;
        if (std::abs(x) > 0.99) ++clipped;
        report.peak = std::max(report.peak, std::abs(x));
    }
    const double n = static_cast<double>(mono.size());
    report.dc_offset = sum / n;
    report.rms_dbfs = to_db(std::sqrt(sum_sq / n));
    report.clipping_ratio = static_cast<double>(clipped) / n;

    // 20ms 帧能量 → 语音帧（前 30%）与噪声帧（后 20%）估计 SNR
    const auto frame_len = static_cast<std::size_t>(std::max(1, sample_rate / 50));
    std::vector<double> frame_rms;
    frame_rms.reserve(mono.size() / frame_len + 1);
    for (std::size_t i = 0; i + frame_len <= mono.size(); i += frame_len) {
        double acc = 0.0;
        for (std::size_t k = 0; k < frame_len; ++k) acc += static_cast<double>(mono[i + k]) * mono[i + k];
        frame_rms.push_back(std::sqrt(acc / static_cast<double>(frame_len)));
    }
    if (!frame_rms.empty()) {
        auto sorted = frame_rms;
        std::sort(sorted.begin(), sorted.end());
        const auto noise_index = static_cast<std::size_t>(0.20 * static_cast<double>(sorted.size() - 1));
        const auto speech_index = static_cast<std::size_t>(0.70 * static_cast<double>(sorted.size() - 1));
        double noise = sorted[noise_index];
        const double speech = sorted[speech_index];
        // 连续说话时第 20 百分位可能仍是人声。短停顿须同时出现在首尾和句内，
        // 各取稳态帧，按三处中最响的一处保守估算。只在边缘补静音不能通过复测。
        if (options.verify_dense_speech && speech > 0 && frame_rms.size() >= 50 &&
            to_db(speech / std::max(noise, kFloor)) < options.min_snr_db) {
            const double quiet = speech * .1;
            const auto nframes = frame_rms.size();
            const auto margin = std::min<std::size_t>(nframes / 5, 15);
            const auto head = *std::max_element(frame_rms.begin(), frame_rms.begin() + 3);
            const auto tail = *std::max_element(frame_rms.end() - 3, frame_rms.end());
            if (head < quiet && tail < quiet) {
                double internal = 0;
                for (auto i = margin; i + margin + 1 < nframes; ++i) {
                    const auto level = std::max(frame_rms[i], frame_rms[i + 1]);
                    if (level >= quiet || level <= kFloor) continue;
                    // 两侧均有发声，排除数字补零和连续的片头片尾静音。
                    if (*std::max_element(frame_rms.begin() + i - margin, frame_rms.begin() + i) < speech * .5 ||
                        *std::max_element(frame_rms.begin() + i + 2, frame_rms.begin() + i + margin + 2) < speech * .5)
                        continue;
                    internal = std::max(internal, level);
                }
                if (internal > 0) {
                    noise = std::max({head, tail, internal});
                    report.used_pause_noise = true;
                }
            }
        }
        report.snr_db = speech > 0.0 ? to_db(speech / std::max(noise, kFloor)) : 0.0;

        // 静音比例：低于 -45 dBFS 的帧
        std::size_t silent = 0;
        for (const double v : frame_rms)
            if (to_db(v) < -45.0) ++silent;
        report.silence_ratio = static_cast<double>(silent) / static_cast<double>(frame_rms.size());
    }

    if (report.peak < options.min_peak) {
        report.ok = false;
        report.reason = "音量过低";
    } else if (report.clipping_ratio > options.max_clipping_ratio) {
        report.ok = false;
        report.reason = "削波过多";
    } else if (report.silence_ratio > options.max_silence_ratio) {
        report.ok = false;
        report.reason = "静音占比过高";
    } else if (report.snr_db < options.min_snr_db) {
        report.ok = false;
        report.reason = "信噪比过低";
    }
    return report;
}

void normalize_audio(std::vector<float>& mono, int sample_rate, const NormalizeOptions& options) {
    if (mono.empty()) return;
    const auto n = static_cast<double>(mono.size());

    if (options.remove_dc) {
        double sum = 0.0;
        for (const float v : mono) sum += v;
        const auto dc = static_cast<float>(sum / n);
        for (auto& v : mono) v -= dc;
    }

    double sum_sq = 0.0;
    for (const float v : mono) sum_sq += static_cast<double>(v) * v;
    const double rms = std::sqrt(sum_sq / n);
    if (rms > kFloor) {
        const double target = std::pow(10.0, options.target_rms_dbfs / 20.0);
        double gain = target / rms;

        // 峰值限幅
        double peak = 0.0;
        for (const float v : mono) peak = std::max(peak, std::abs(static_cast<double>(v)));
        if (peak * gain > options.max_peak) gain = options.max_peak / std::max(peak, kFloor);

        for (auto& v : mono) v = static_cast<float>(static_cast<double>(v) * gain);
    }

    // 首尾淡化，避免切点处爆音
    const auto fade = static_cast<std::size_t>(std::max(1.0, options.fade_seconds * sample_rate));
    const std::size_t count = std::min(fade, mono.size() / 2);
    for (std::size_t i = 0; i < count; ++i) {
        const auto w = static_cast<float>(static_cast<double>(i) / static_cast<double>(count));
        mono[i] *= w;
        mono[mono.size() - 1 - i] *= w;
    }
}

} // namespace voc::vocsp
