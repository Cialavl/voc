// test_norm_pcm16.cpp —— 官方推理口径：输入峰值归一化 + 输出 int16 量化。
//
// 期望值由官方 Python 公式生成（与 infer/vc/modules.py:243-245、infer/vc/pipeline.py:402-406
// 完全相同的 numpy 运算）：
//   quantize(x): audio_max = max(|x|)/0.99; max_int16 = 32768; if audio_max>1: max_int16/=audio_max;
//                (x*max_int16).astype(np.int16)
// 该测试自包含、不依赖 RVC 仓库的参考张量，作为 P0-2（推理输入/输出数值对齐）的回归。

#include "rvc/core/audio.hpp"
#include "rvc/core/utf8_path.hpp"
#include "rvc/pipeline/offline.hpp"
#include "test_util.hpp"

#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <string>
#include <vector>

namespace {

torch::Tensor f32(std::initializer_list<double> values) {
    std::vector<float> data;
    data.reserve(values.size());
    for (double value : values) {
        data.push_back(static_cast<float>(value));
    }
    return torch::from_blob(data.data(), {static_cast<int64_t>(data.size())}, torch::kFloat32).clone();
}

torch::Tensor i16(std::initializer_list<int64_t> values) {
    std::vector<int16_t> data;
    data.reserve(values.size());
    for (int64_t value : values) {
        data.push_back(static_cast<int16_t>(value));
    }
    return torch::from_blob(data.data(), {static_cast<int64_t>(data.size())}, torch::kInt16).clone();
}

/// 小端 float32 原始文件（test/dump_resample_reference.py 写的 ffmpeg 参考）。
std::vector<float> read_f32_raw(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        return {};
    }
    const auto bytes = static_cast<std::size_t>(stream.tellg());
    stream.seekg(0);
    std::vector<float> values(bytes / sizeof(float));
    if (!values.empty()) {
        stream.read(reinterpret_cast<char*>(values.data()),
                    static_cast<std::streamsize>(values.size() * sizeof(float)));
    }
    return values;
}

/// 输入重采样数值对比（审计 #18）：C++ 离线输入滤波器与官方 ffmpeg 路径
/// （infer/audio.py::_load_audio_ffmpeg：-f f32le -acodec pcm_f32le -ac 1 -ar 16000）。
/// 参考目录由 test/dump_resample_reference.py 生成；未设置 RVC_RESAMPLE_REF_DIR 时跳过。
void check_resample_against_ffmpeg(rvc::test::Report& report) {
    const char* directory_text = std::getenv("RVC_RESAMPLE_REF_DIR");
    if (directory_text == nullptr || *directory_text == '\0') {
        std::printf("[SKIP] resample_ffmpeg（未设置 RVC_RESAMPLE_REF_DIR）\n");
        return;
    }
    const auto directory = rvc::core::utf8_path(directory_text);
    std::error_code error;
    if (!std::filesystem::is_directory(directory, error)) {
        std::printf("[SKIP] resample_ffmpeg（目录不存在：%s）\n", directory_text);
        return;
    }
    std::vector<std::filesystem::path> inputs;
    for (const auto& entry : std::filesystem::directory_iterator(
             directory, std::filesystem::directory_options::skip_permission_denied, error)) {
        if (error) {
            break;
        }
        if (!entry.is_regular_file(error)) {
            continue;
        }
        if (entry.path().extension() == ".wav") {
            inputs.push_back(entry.path());
        }
    }
    std::ranges::sort(inputs);
    if (inputs.empty()) {
        std::printf("[SKIP] resample_ffmpeg（目录里没有输入 wav）\n");
        return;
    }
    for (const auto& input : inputs) {
        const std::string stem = input.stem().string();
        const auto reference_path = directory / (stem + "_16k_ref.f32");
        auto reference = read_f32_raw(reference_path);
        auto audio = rvc::core::load_wav(input);
        if (!audio) {
            report.check_condition("resample_" + stem, false);
            std::printf("[FAIL] resample_%-18s 读取输入失败：%s\n", stem.c_str(), audio.error().c_str());
            continue;
        }
        if (!std::filesystem::is_regular_file(reference_path)) {
            std::printf("[SKIP] resample_%-18s 缺参考 %s_16k_ref.f32\n", stem.c_str(), stem.c_str());
            continue;
        }
        auto resampled = rvc::core::resample_inference_input(*audio);
        if (!resampled) {
            report.check_condition("resample_" + stem, false);
            std::printf("[FAIL] resample_%-18s 重采样失败：%s\n", stem.c_str(), resampled.error().c_str());
            continue;
        }
        const auto cpp = resampled->samples.to(torch::kFloat64);
        const int64_t cpp_count = cpp.numel();
        const int64_t ref_count = static_cast<int64_t>(reference.size());
        const int64_t common = std::min(cpp_count, ref_count);
        if (common <= 0) {
            report.check_condition("resample_" + stem, cpp_count == 0 && ref_count == 0);
            continue;
        }
        auto cpp_slice = cpp.slice(0, 0, common);
        auto ref_slice = torch::from_blob(reference.data(), {ref_count}, torch::kFloat32)
                             .to(torch::kFloat64)
                             .slice(0, 0, common);
        const auto diff = cpp_slice - ref_slice;
        const double max_abs = diff.abs().max().item<double>();
        const double ref_energy = ref_slice.pow(2).sum().item<double>();
        const double error_energy = diff.pow(2).sum().item<double>();
        const double snr_db =
            (ref_energy > 0.0 && error_energy > 0.0)
                ? 10.0 * std::log10(ref_energy / error_energy)
                : (error_energy == 0.0 ? 999.0 : -999.0);
        std::printf("[INFO] resample_%-18s %d->16000 Hz  cpp=%lld ref=%lld max_abs=%.6e SNR=%.2f dB\n",
                    stem.c_str(), audio->sample_rate, static_cast<long long>(cpp_count),
                    static_cast<long long>(ref_count), max_abs, snr_db);
        report.check_condition("resample_" + stem, cpp_count == ref_count && max_abs <= 2.0e-6 && snr_db >= 110.0);
    }
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("[norm_pcm16] start\n");
    rvc::test::Report report;

    constexpr std::uint64_t gib = 1ULL << 30;
    using rvc::pipeline::select_offline_chunk_profile;
    const auto verify_profile = [&report](const char* label, auto profile,
                                         int64_t pad, int64_t query, int64_t center, int64_t max) {
        report.check_condition(label, profile.pad == pad && profile.query == query &&
                                          profile.center == center && profile.max == max);
    };
    verify_profile("chunk_cpu", select_offline_chunk_profile(torch::kFloat32, std::nullopt), 1, 6, 38, 41);
    verify_profile("chunk_cuda_4gb_fp32", select_offline_chunk_profile(torch::kFloat32, 4 * gib), 1, 5, 30, 32);
    verify_profile("chunk_cuda_4gb_fp16", select_offline_chunk_profile(torch::kHalf, 4 * gib), 1, 5, 30, 32);
    verify_profile("chunk_cuda_below_threshold",
                   select_offline_chunk_profile(torch::kHalf, 4 * gib + 3 * gib / 5), 1, 5, 30, 32);
    verify_profile("chunk_cuda_above_threshold",
                   select_offline_chunk_profile(torch::kHalf, 4 * gib + 3 * gib / 5 + 1), 3, 10, 60, 65);
    verify_profile("chunk_cuda_8gb_fp32", select_offline_chunk_profile(torch::kFloat32, 8 * gib), 1, 6, 38, 41);

    // ---- int16 量化：三组由 numpy 生成的期望值（容差 1 LSB，吸收 float32 舍入差异） ----
    const auto peak1 = f32({0.0, 0.5, -0.5, 0.25, -0.25, 1.0, -1.0, 0.123456, -0.987654});
    report.check("pcm16_peak1", rvc::core::pcm16_quantize_like_python(peak1),
                 i16({0, 16220, -16220, 8110, -8110, 32440, -32440, 4004, -32039}), 1.0);

    const auto peak05 = f32({0.0, 0.1, -0.2, 0.5, -0.5, 0.333333, -0.777777});
    report.check("pcm16_peak05", rvc::core::pcm16_quantize_like_python(peak05),
                 i16({0, 3276, -6553, 16384, -16384, 10922, -25486}), 1.0);

    const auto tiny = f32({0.0, 0.001, -0.001});
    report.check("pcm16_tiny", rvc::core::pcm16_quantize_like_python(tiny), i16({0, 32, -32}), 1.0);

    // ---- 输入峰值归一化：峰值 1.0 → 压到 0.95；峰值 0.5 → 原样 ----
    report.check("normalize_peak1", rvc::core::normalize_input_peak(peak1, 0.95),
                 f32({0.0, 0.4749999940395355, -0.4749999940395355, 0.23749999701976776,
                      -0.23749999701976776, 0.949999988079071, -0.949999988079071,
                      0.11728319525718689, -0.9382712244987488}),
                 1e-6);
    report.check("normalize_unchanged", rvc::core::normalize_input_peak(peak05, 0.95), peak05, 0.0);
    // 空输入：返回空张量（compare_tensors 对空张量不能取 max，改用布尔断言）。
    const auto empty = torch::empty({0}, torch::kFloat32);
    report.check_condition("normalize_empty_numel", rvc::core::normalize_input_peak(empty, 0.95).numel() == 0);
    report.check_condition("pcm16_empty_numel",
                           rvc::core::pcm16_quantize_like_python(empty).numel() == 0);

    // ---- WAV 落盘往返：读回的样本应等于「量化值 / 32768」（PCM16 精确可表示） ----
    const auto temp = std::filesystem::temp_directory_path() / "rvc_cpp_norm_pcm16.wav";
    auto saved = rvc::core::save_wav_pcm16(temp, peak1, 48000);
    if (!saved) {
        std::printf("[FAIL] save_wav_pcm16: %s\n", saved.error().c_str());
        return 1;
    }
    auto loaded = rvc::core::load_wav(temp);
    if (!loaded) {
        std::printf("[FAIL] load_wav: %s\n", loaded.error().c_str());
        return 1;
    }
    if (loaded->sample_rate != 48000) {
        std::printf("[FAIL] wav sample_rate: %d\n", loaded->sample_rate);
        return 1;
    }
    const auto expected_float =
        rvc::core::pcm16_quantize_like_python(peak1).to(torch::kFloat32) / 32768.0;
    report.check("wav_roundtrip_pcm16", loaded->samples, expected_float, 0.0);
    std::filesystem::remove(temp);

    // ---- 输入重采样（审计 #18）：C++ core::resample vs 官方 ffmpeg 16 kHz 路径 ----
    check_resample_against_ffmpeg(report);

    std::printf("[norm_pcm16] %s\n", report.failures() == 0 ? "OK" : "FAILED");
    return report.exit_code();
}
