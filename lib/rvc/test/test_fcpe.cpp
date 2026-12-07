// test_fcpe.cpp —— FCPE（torchfcpe 导出图）f0 提取的验证。
//
// 两部分：
//   A. 自检：合成 220 Hz 正弦 / 静音 → 中位 f0、清浊判决、帧数公式（N/160+1）。
//   B. 逐帧对拍（可选）：与官方 RVC 的 Python 参考（torchfcpe 原生 infer，local_argmax/0.006）
//      比较。参考数据由 code/lib/rvc/tools/ref/export_fcpe.py --ref-dir 生成；默认目录
//      out/tmp/rvc_fcpe_ref/refs，可用 RVC_FCPE_REF_DIR 覆盖；模型可用 RVC_FCPE_MODEL 覆盖。
//      对拍口径：① 帧数完全一致；② 清浊判决一致率；③ 都判浊帧上的 f0 相对误差
//      （容差说明：C++ 侧 LibTorch 2.15 与本机 Python torch 2.7 的 float32 FFT/matmul 舍入不同，
//       近阈值帧可能清浊翻转；正弦等强周期信号逐帧一致，带噪声/谐波信号允许 ~3% 帧差异。
//       参考 f0 基于与 C++ 完全相同的 PCM16 量化音频计算，排除量化影响。）
//
// 模型文件默认在 RVC 仓库 assets/fcpe/fcpe.pt（测试从 voc 根或 out/bin 运行，下面给候选路径）。
#include "rvc/core/audio.hpp"
#include "rvc/models/fcpe.hpp"
#include "rvc/models/dml/ort_dml.hpp"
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

std::filesystem::path resolve_model() {
    if (const char* env = std::getenv("RVC_FCPE_MODEL"); env != nullptr && *env != '\0') {
        return std::filesystem::u8path(env);
    }
    const std::vector<std::filesystem::path> candidates = {
        "assets/fcpe/fcpe.pt",
        "../../Retrieval-based-Voice-Conversion-WebUI/assets/fcpe/fcpe.pt",
        "../../../Retrieval-based-Voice-Conversion-WebUI/assets/fcpe/fcpe.pt",
        "../../Retrieval-based-Voice-Conversion-WebUI/rvc_cpp/assets/fcpe/fcpe.pt",
    };
    for (const auto& candidate : candidates) {
        std::error_code error;
        if (std::filesystem::is_regular_file(candidate, error)) {
            return candidate;
        }
    }
    return {};
}

std::filesystem::path resolve_ref_dir() {
    if (const char* env = std::getenv("RVC_FCPE_REF_DIR"); env != nullptr && *env != '\0') {
        return std::filesystem::u8path(env);
    }
    return std::filesystem::u8path("out/tmp/rvc_fcpe_ref/refs");
}

std::vector<float> make_signal(double seconds, const std::function<double(double)>& generator) {
    const int64_t count = static_cast<int64_t>(seconds * kSampleRate);
    std::vector<float> samples(static_cast<size_t>(count), 0.0F);
    for (int64_t i = 0; i < count; ++i) {
        samples[static_cast<size_t>(i)] = static_cast<float>(generator(static_cast<double>(i) / kSampleRate));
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

double voiced_ratio(const std::vector<float>& f0) {
    if (f0.empty()) return 0.0;
    size_t voiced = 0;
    for (const float value : f0) {
        if (value > 0.0F) ++voiced;
    }
    return static_cast<double>(voiced) / static_cast<double>(f0.size());
}

double voiced_median(const std::vector<float>& f0) {
    std::vector<double> values;
    for (const float value : f0) {
        if (value > 0.0F) values.push_back(static_cast<double>(value));
    }
    return median(values);
}

std::string utf8_of(const std::filesystem::path& path) {
    const std::u8string text = path.u8string();
    return std::string(reinterpret_cast<const char*>(text.c_str()), text.size());
}

std::vector<float> read_f32_file(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        throw std::runtime_error("cannot open " + utf8_of(path));
    }
    const std::streamsize bytes = stream.tellg();
    stream.seekg(0);
    std::vector<float> values(static_cast<size_t>(bytes / static_cast<std::streamsize>(sizeof(float))));
    if (!values.empty()) {
        stream.read(reinterpret_cast<char*>(values.data()), bytes);
    }
    return values;
}

void compare_pitch(const std::string& name, const std::vector<float>& f0,
                   const std::vector<float>& reference, rvc::test::Report& report);

void compare_case(const std::filesystem::path& dir, const rvc::models::Fcpe& model, const std::string& name,
                  rvc::test::Report& report) {
    const auto wav_path = dir / (name + ".wav");
    const auto ref_path = dir / (name + ".fcpe_f0.f32");
    if (!std::filesystem::exists(wav_path) || !std::filesystem::exists(ref_path)) {
        std::printf("[SKIP] %-24s 参考文件缺失\n", name.c_str());
        return;
    }
    auto audio = rvc::core::load_wav(wav_path);
    if (!audio) {
        report.check_condition("fcpe/" + name + "/load_wav", false);
        std::printf("        %s\n", audio.error().c_str());
        return;
    }
    const auto started = std::chrono::steady_clock::now();
    std::vector<float> f0;
    try {
        f0 = model.infer_from_audio(audio->samples);
    } catch (const std::exception& error) {
        report.check_condition("fcpe/" + name + "/infer", false);
        std::printf("        %s\n", error.what());
        return;
    }
    const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - started)
                                  .count();
    const std::vector<float> reference = read_f32_file(ref_path);
    std::printf("[time] %-24s %.1f ms（%.2f s 音频）\n", name.c_str(), elapsed_ms,
                static_cast<double>(audio->samples.numel()) / kSampleRate);

    compare_pitch(name, f0, reference, report);
}

void compare_pitch(const std::string& name, const std::vector<float>& f0,
                   const std::vector<float>& reference, rvc::test::Report& report) {
    report.check_condition("fcpe/" + name + "/frames", f0.size() == reference.size());
    std::printf("        frames=%zu ref=%zu\n", f0.size(), reference.size());
    if (f0.size() != reference.size()) {
        return;
    }
    size_t agree = 0;
    size_t both_voiced = 0;
    double max_rel_permille = 0.0;
    double sum_rel_permille = 0.0;
    size_t outliers = 0;
    for (size_t i = 0; i < f0.size(); ++i) {
        const bool actual_voiced = f0[i] > 0.0F;
        const bool expected_voiced = reference[i] > 0.0F;
        if (actual_voiced == expected_voiced) ++agree;
        if (outliers < 8 && (actual_voiced != expected_voiced ||
                             (expected_voiced && std::abs(f0[i] - reference[i]) > 0.05 * reference[i]))) {
            ++outliers;
            std::printf("        frame %zu: actual=%.5f reference=%.5f Hz\n", i, f0[i], reference[i]);
        }
        if (actual_voiced && expected_voiced) {
            ++both_voiced;
            const double rel = 1000.0 * std::fabs(static_cast<double>(f0[i]) - static_cast<double>(reference[i])) /
                               std::max(1e-9, static_cast<double>(reference[i]));
            max_rel_permille = std::max(max_rel_permille, rel);
            sum_rel_permille += rel;
        }
    }
    const double agreement = f0.empty() ? 1.0 : static_cast<double>(agree) / static_cast<double>(f0.size());
    report.check_condition("fcpe/" + name + "/voiced_agreement", agreement >= 0.97);
    std::printf("        voiced_agreement=%.4f both_voiced=%zu\n", agreement, both_voiced);
    if (both_voiced > 0) {
        const double mean_rel = sum_rel_permille / static_cast<double>(both_voiced);
        report.check_condition("fcpe/" + name + "/f0_mean_rel_permille", mean_rel <= 10.0);
        report.check_condition("fcpe/" + name + "/f0_max_rel_permille", max_rel_permille <= 50.0);
        std::printf("        f0 相对误差（‰）：max=%.4f mean=%.4f\n", max_rel_permille, mean_rel);
    }
}

}  // namespace

int main(int argc, char** argv) {
    rvc::test::Report report;
    const std::filesystem::path model_path = resolve_model();
    if (model_path.empty()) {
        std::printf("[SKIP] 找不到 FCPE 模型（assets/fcpe/fcpe.pt）；可用 RVC_FCPE_MODEL 指定\n");
        return 0;
    }
    std::shared_ptr<rvc::models::dml::DmlBackend> backend;
    if (argc > 1) {
        if (argc != 3 && argc != 4) { std::printf("rvc_test_fcpe [RVC_ROOT dml:N [speech.wav]]\n"); return 2; }
        const auto adapter = rvc::models::dml::parse_adapter(argv[2]);
        if (!adapter) return 2;
        rvc::models::dml::DmlOptions options;
        options.rvc_root = std::filesystem::u8path(argv[1]);
        options.adapter_index = *adapter;
        auto result = rvc::models::dml::DmlBackend::load_features(options, true, false);
        if (!result) { std::printf("[FATAL] %s\n", result.error().c_str()); return 1; }
        backend = std::move(*result);
        std::printf("[fcpe] DXGI %d: %s\n", *adapter, rvc::models::dml::adapter_name(*adapter).c_str());
    }
    auto loaded = rvc::models::Fcpe::load(model_path, backend);
    if (!loaded) {
        std::printf("[FATAL] %s\n", loaded.error().c_str());
        return 1;
    }
    const rvc::models::Fcpe& model = **loaded;
    if (backend) report.check_condition("fcpe/DirectML", model.uses_directml());
    if (argc == 4) {
        auto reference = rvc::models::Fcpe::load(std::filesystem::u8path(argv[1]) / "assets/fcpe/fcpe.pt");
        auto audio = rvc::core::load_audio(std::filesystem::u8path(argv[3]));
        if (!reference || !audio) return 2;
        auto mono = rvc::core::resample(*audio, kSampleRate);
        if (!mono) return 2;
        auto x = rvc::core::highpass_48hz(rvc::core::normalize_input_peak(mono->samples));
        auto pad = std::min<int64_t>(kSampleRate, x.numel() - 1);
        if (pad < 1) return 2;
        auto padded = torch::cat({x.slice(0, 1, pad + 1).flip({0}), x,
                                  x.slice(0, x.numel() - pad - 1, x.numel() - 1).flip({0})});
        const auto expected = (*reference)->infer_from_audio(padded);
        compare_pitch("offline_speech", model.infer_from_audio(padded), expected, report);
    }
    std::printf("[fcpe] 模型：%s\n", utf8_of(model_path).c_str());

    // A. 自检：220 Hz 正弦（1 s）+ 静音（0.5 s）。
    {
        std::vector<float> sine = make_signal(1.0, [](double t) { return 0.3 * std::sin(2.0 * kPi * 220.0 * t); });
        const torch::Tensor tensor = torch::from_blob(sine.data(), {1, static_cast<int64_t>(sine.size())},
                                                     torch::TensorOptions().dtype(torch::kFloat32))
                                         .clone();
        const std::vector<float> f0 = model.infer_from_audio(tensor);
        report.check_condition("fcpe/self/frames_formula", static_cast<int64_t>(f0.size()) == rvc::models::Fcpe::frame_count(static_cast<int64_t>(sine.size())));
        const double ratio = voiced_ratio(f0);
        const double hz = voiced_median(f0);
        report.check_condition("fcpe/self/sine_voiced", ratio > 0.95);
        report.check_condition("fcpe/self/sine_hz", std::fabs(hz - 220.0) / 220.0 < 0.01);
        std::printf("[self] sine_220: frames=%zu voiced=%.3f median=%.3f Hz\n", f0.size(), ratio, hz);

        std::vector<float> quiet(static_cast<size_t>(kSampleRate / 2), 0.0F);
        const torch::Tensor quiet_tensor = torch::from_blob(quiet.data(), {1, static_cast<int64_t>(quiet.size())},
                                                           torch::TensorOptions().dtype(torch::kFloat32))
                                               .clone();
        const std::vector<float> quiet_f0 = model.infer_from_audio(quiet_tensor);
        report.check_condition("fcpe/self/silence_unvoiced", voiced_ratio(quiet_f0) < 0.01);
        std::printf("[self] silence: frames=%zu voiced=%.3f\n", quiet_f0.size(), voiced_ratio(quiet_f0));
    }

    // B. 对拍（可选参考目录）。
    const std::filesystem::path ref_dir = resolve_ref_dir();
    if (std::filesystem::is_directory(ref_dir)) {
        for (const std::string& name : {"speech_like", "sine_220", "silence"}) {
            compare_case(ref_dir, model, name, report);
        }
    } else {
        std::printf("[SKIP] 参考目录不存在：%s（用 tools/ref/export_fcpe.py --ref-dir 生成）\n",
                    utf8_of(ref_dir).c_str());
    }
    return report.exit_code();
}
