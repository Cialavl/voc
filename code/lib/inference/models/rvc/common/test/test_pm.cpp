// test_pm.cpp —— Praat AC（pm）f0 移植的验证。
//
// 两部分：
//   A. 自检（不依赖外部数据）：合成信号 + 已知 f0 的恢复误差、帧数公式、静音/噪声清浊行为。
//   B. 逐帧对拍（可选）：与 parselmouth（Praat 本体，parselmouth 0.4.7）的输出比较。
//      参考数据由 code/lib/rvc/tools/ref/dump_pm_reference.py 生成；
//      默认目录 out/tmp/rvc_pm_ref/refs，可用环境变量 RVC_PM_REF_DIR 覆盖；
//      目录不存在时打印 [SKIP] 并只跑自检。
//
// 对拍口径：逐个用例读 <name>.wav（PCM16，C++ load_wav 按 /32768 还原，与 Python 侧逐位一致）
// 与 <name>.pm_f0.f32（ParSelmouth selected_array["frequency"]，0 = 清音），比较
//   ① 帧数完全一致；② 清浊判决一致率；③ 双方都判为浊音的帧上 f0 的相对误差。

#include "rvc/core/audio.hpp"
#include "rvc/models/pm.hpp"
#include "test_util.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

namespace {

constexpr int kSampleRate = 16000;
constexpr double kPi = 3.14159265358979323846;

std::vector<float> make_signal(double seconds, const std::function<double(double)>& generator) {
    const int64_t count = static_cast<int64_t>(seconds * kSampleRate);
    std::vector<float> samples(static_cast<size_t>(count), 0.0F);
    for (int64_t i = 0; i < count; ++i) {
        samples[static_cast<size_t>(i)] = static_cast<float>(generator(static_cast<double>(i) / kSampleRate));
    }
    return samples;
}

/// 谐波复合：f0(t) 由调用方给出；返回指定振幅的 1..n 次谐波。
std::vector<float> harmonic_complex(double seconds, double f0,
                                    const std::vector<double>& amplitudes) {
    const int64_t count = static_cast<int64_t>(seconds * kSampleRate);
    std::vector<float> samples(static_cast<size_t>(count), 0.0F);
    double phase = 0.0;
    for (int64_t i = 0; i < count; ++i) {
        phase += 2.0 * kPi * f0 / kSampleRate;
        double value = 0.0;
        for (size_t h = 0; h < amplitudes.size(); ++h) {
            value += amplitudes[h] * std::sin(static_cast<double>(h + 1) * phase);
        }
        samples[static_cast<size_t>(i)] = static_cast<float>(value);
    }
    return samples;
}

double median(std::vector<double> values) {
    if (values.empty()) {
        return 0.0;
    }
    std::sort(values.begin(), values.end());
    const size_t mid = values.size() / 2;
    return (values.size() % 2 == 0) ? 0.5 * (values[mid - 1] + values[mid]) : values[mid];
}

struct VoicedStats {
    int64_t voiced = 0;
    double median_hz = 0.0;
};

VoicedStats voiced_stats(const std::vector<float>& f0) {
    VoicedStats stats;
    std::vector<double> values;
    for (const float value : f0) {
        if (value > 0.0F) {
            ++stats.voiced;
            values.push_back(static_cast<double>(value));
        }
    }
    stats.median_hz = median(values);
    return stats;
}

/// 相对误差百分比（相对参考值）。
double relative_error_permille(double actual, double expected) {
    if (expected == 0.0) {
        return 0.0;
    }
    return 1000.0 * std::fabs(actual - expected) / expected;
}

std::vector<float> read_f32_file(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        throw std::runtime_error("cannot open " + path.string());
    }
    const std::streamsize bytes = stream.tellg();
    stream.seekg(0);
    std::vector<float> values(static_cast<size_t>(bytes / static_cast<std::streamsize>(sizeof(float))));
    if (!values.empty()) {
        stream.read(reinterpret_cast<char*>(values.data()), bytes);
    }
    return values;
}

void compare_case(const std::filesystem::path& dir, const std::string& name,
                  rvc::test::Report& report) {
    const auto wav_path = dir / (name + ".wav");
    const auto ref_path = dir / (name + ".pm_f0.f32");
    if (!std::filesystem::exists(wav_path) || !std::filesystem::exists(ref_path)) {
        std::printf("[SKIP] %-24s 参考文件缺失\n", name.c_str());
        return;
    }
    auto audio = rvc::core::load_wav(wav_path);
    if (!audio) {
        report.check_condition("pm/" + name + "/load_wav", false);
        std::printf("        %s\n", audio.error().c_str());
        return;
    }
    if (audio->sample_rate != kSampleRate) {
        report.check_condition("pm/" + name + "/sample_rate", false);
        return;
    }
    const std::vector<float> samples = rvc::core::to_vector(audio->samples);
    const std::vector<float> reference = read_f32_file(ref_path);

    std::vector<float> actual;
    try {
        const auto started = std::chrono::steady_clock::now();
        actual = rvc::models::pm::pitch_ac(samples);
        const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - started)
                                      .count();
        const double seconds = static_cast<double>(samples.size()) / kSampleRate;
        std::printf("[time] %-24s %6.1f ms（%.2f s 音频，%.3f× 实时）\n", name.c_str(), elapsed_ms,
                    seconds, elapsed_ms / 1000.0 / seconds);
    } catch (const std::exception& error) {
        report.check_condition("pm/" + name + "/pitch_ac", false);
        std::printf("        %s\n", error.what());
        return;
    }

    char label[160];
    std::snprintf(label, sizeof(label), "pm/%s/frames", name.c_str());
    report.check_condition(label, actual.size() == reference.size());

    if (actual.size() != reference.size()) {
        std::printf("        actual=%zu reference=%zu\n", actual.size(), reference.size());
        return;
    }
    const int64_t frames = static_cast<int64_t>(actual.size());
    int64_t agree = 0;
    int64_t both_voiced = 0;
    int64_t voiced_only_actual = 0;
    int64_t voiced_only_reference = 0;
    double max_permille = 0.0;
    double worst_frame = -1.0;
    std::vector<double> permille;
    for (int64_t i = 0; i < frames; ++i) {
        const bool a_voiced = actual[static_cast<size_t>(i)] > 0.0F;
        const bool r_voiced = reference[static_cast<size_t>(i)] > 0.0F;
        if (a_voiced == r_voiced) {
            ++agree;
        } else if (a_voiced) {
            ++voiced_only_actual;
        } else {
            ++voiced_only_reference;
        }
        if (a_voiced && r_voiced) {
            ++both_voiced;
            const double permille_value = relative_error_permille(
                static_cast<double>(actual[static_cast<size_t>(i)]),
                static_cast<double>(reference[static_cast<size_t>(i)]));
            permille.push_back(permille_value);
            if (permille_value > max_permille) {
                max_permille = permille_value;
                worst_frame = static_cast<double>(i);
            }
        }
    }
    const double agreement = frames > 0 ? static_cast<double>(agree) / static_cast<double>(frames) : 0.0;
    std::snprintf(label, sizeof(label), "pm/%s/voiced_agreement", name.c_str());
    report.check_condition(label, agreement >= 0.99);
    std::printf("        frames=%lld agree=%.4f (a-only=%lld r-only=%lld) both_voiced=%lld\n",
                static_cast<long long>(frames), agreement,
                static_cast<long long>(voiced_only_actual),
                static_cast<long long>(voiced_only_reference),
                static_cast<long long>(both_voiced));
    if (both_voiced > 0) {
        std::snprintf(label, sizeof(label), "pm/%s/f0_max_permille", name.c_str());
        report.check_condition(label, max_permille <= 1.0);
        std::printf("        f0 相对误差（‰）：max=%.4f @frame=%.0f median=%.4f p99=%.4f\n",
                    max_permille, worst_frame, median(permille),
                    permille.empty() ? 0.0
                                     : [&permille] {
                                           std::sort(permille.begin(), permille.end());
                                           return permille[permille.size() * 99 / 100];
                                       }());
    }
}

/// 自检：合成信号 f0 恢复、帧数公式、静音/噪声行为。
void run_self_checks(rvc::test::Report& report) {
    // 1) 帧数公式：floor((duration - 0.06)/0.01) + 1
    const int64_t expected_2s = static_cast<int64_t>(std::floor((2.0 - 0.06) / 0.01)) + 1;  // 195
    report.check_condition("pm/frame_count/2s",
                           rvc::models::pm::frame_count(2 * kSampleRate, kSampleRate) == expected_2s);
    report.check_condition("pm/frame_count/too_short",
                           rvc::models::pm::frame_count(100, kSampleRate) == 0);

    // 2) 220 Hz 正弦（含二次谐波）：浊音帧中位 f0 误差 < 0.3%
    {
        const auto signal = harmonic_complex(2.0, 220.0, {0.30, 0.06, 0.0});
        const auto f0 = rvc::models::pm::pitch_ac(signal);
        const auto stats = voiced_stats(f0);
        std::printf("[self] sine 220 Hz：frames=%zu voiced=%lld median=%.3f Hz\n", f0.size(),
                    static_cast<long long>(stats.voiced), stats.median_hz);
        report.check_condition("pm/self/sine220/frames", static_cast<int64_t>(f0.size()) == expected_2s);
        report.check_condition("pm/self/sine220/voiced_ratio",
                               stats.voiced >= static_cast<int64_t>(f0.size()) * 9 / 10);
        report.check_condition("pm/self/sine220/median_percent",
                               std::fabs(stats.median_hz - 220.0) / 220.0 * 100.0 < 0.3);
    }

    // 3) 120 Hz 谐波复合（6 次谐波）：中位误差 < 1%
    {
        const auto signal = harmonic_complex(2.0, 120.0, {0.18, 0.09, 0.06, 0.045, 0.036, 0.03});
        const auto f0 = rvc::models::pm::pitch_ac(signal);
        const auto stats = voiced_stats(f0);
        std::printf("[self] harm 120 Hz：voiced=%lld median=%.3f Hz\n",
                    static_cast<long long>(stats.voiced), stats.median_hz);
        report.check_condition("pm/self/harm120/voiced_ratio",
                               stats.voiced >= static_cast<int64_t>(f0.size()) * 9 / 10);
        report.check_condition("pm/self/harm120/median_percent",
                               std::fabs(stats.median_hz - 120.0) / 120.0 * 100.0 < 1.0);
    }

    // 4) 全静音：全部清音
    {
        const std::vector<float> silence(static_cast<size_t>(1.5 * kSampleRate), 0.0F);
        const auto f0 = rvc::models::pm::pitch_ac(silence);
        const auto stats = voiced_stats(f0);
        report.check_condition("pm/self/silence/all_unvoiced", stats.voiced == 0);
    }

    // 5) 白噪声：大部分清音（< 30% 浊音）
    {
        std::vector<float> noise(static_cast<size_t>(2.0 * kSampleRate), 0.0F);
        std::uint32_t state = 0x12345678U;
        for (auto& value : noise) {
            state = state * 1664525U + 1013904223U;
            const double unit = static_cast<double>(state >> 8) / 16777216.0;
            value = static_cast<float>((unit - 0.5) * 0.2);
        }
        const auto f0 = rvc::models::pm::pitch_ac(noise);
        const auto stats = voiced_stats(f0);
        std::printf("[self] noise：voiced=%lld/%zu\n", static_cast<long long>(stats.voiced), f0.size());
        report.check_condition("pm/self/noise/mostly_unvoiced",
                               stats.voiced < static_cast<int64_t>(f0.size()) * 3 / 10);
    }

    // 6) 缺失基频（150 Hz 只含 2/3 次谐波）：octaveCost 应选 150 而非倍频
    {
        const auto signal = harmonic_complex(2.0, 150.0, {0.0, 0.20, 0.14});
        const auto f0 = rvc::models::pm::pitch_ac(signal);
        const auto stats = voiced_stats(f0);
        std::printf("[self] missing-fundamental 150 Hz：voiced=%lld median=%.3f Hz\n",
                    static_cast<long long>(stats.voiced), stats.median_hz);
        report.check_condition("pm/self/octave/median_percent",
                               std::fabs(stats.median_hz - 150.0) / 150.0 * 100.0 < 3.0);
    }
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    rvc::test::Report report;
    std::printf("[pm] Praat AC（pm）f0 移植验证\n");

    run_self_checks(report);

    // —— 与 parselmouth 参考逐帧对拍（可选）——
    std::filesystem::path reference_dir = "out/tmp/rvc_pm_ref/refs";
    if (const char* env = std::getenv("RVC_PM_REF_DIR"); env != nullptr && *env != '\0') {
        reference_dir = env;
    }
    if (std::filesystem::is_directory(reference_dir)) {
        std::printf("== 参考对拍：%s ==\n", reference_dir.string().c_str());
        for (const std::string name : {"sine_220", "harm_120", "chirp_100_400",
                                       "harm_missing_fundamental", "noise", "silence",
                                       "voiced_unvoiced_mix", "speech_ref"}) {
            compare_case(reference_dir, name, report);
        }
    } else {
        std::printf("[SKIP] 参考目录不存在（%s）：只跑自检。\n", reference_dir.string().c_str());
        std::printf("       生成：python code/lib/rvc/tools/ref/dump_pm_reference.py --out %s\n",
                    reference_dir.string().c_str());
    }

    std::printf("[pm] failures=%d\n", report.failures());
    return report.exit_code();
}
