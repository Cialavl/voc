// rvc_test_train_features —— RVC 训练 mel / f0 特征工具（rvc::train）数值与行为测试（P0-3 官方口径）。
//
// 官方依据（RVC = 工作区内 Retrieval-based-Voice-Conversion-WebUI）：
//   train/mel_processing.py::mel_spectrogram_torch(center=False)：
//     reflect pad (n_fft-hop)/2 → torch.stft(center=False) → sqrt(re²+im²+2e-7)
//     → librosa.filters.mel(htk=False/slaney) → ln(clamp(x,2e-6))
//   configs/{v1,v2}/*.json：32k=1024/320/80、40k=2048/400/125、48k=2048/480/128；
//   train.segment_size：32k=12800、40k=12800、48k v1=11520、48k v2=17280。
//
// 覆盖：
//   1) 官方 configs 参数表（n_fft/win/hop/n_mels/fmax）与训练段长表（training_segment_size_samples）；
//   2) mel_filterbank vs librosa 官方参考（32k/40k/48k 各按自己的 n_fft/n_mels）；
//   3) log_mel_spectrogram vs 官方 mel_spectrogram_torch（同一 wav）：
//        a. 精确公式参考 = 官方代码 + double 输入 + double hann 窗（预置官方窗缓存）：
//           验收主判据 max_abs <= 1e-5（C++ 内部 float64，应与官方公式对齐到 ~1e-7）；
//        b. 官方 as-run float32 参考（float32 窗 + float32 FFT，实际训练口径）：官方自身相对
//           精确公式在低能量 bin 经 ln 放大到 ~3.5e-4（fp32 舍入噪声，任何独立实现都无法逐位
//           对齐）；判据 = C++ 与 f32 的差异 <= 官方 f32 相对精确公式的噪声 + 1e-5；
//      同时验证帧数 = floor(N/hop)（无半帧偏移、无 +1 帧）；
//   4) 训练段长切片（模拟 y_hat）的 mel：帧数 = segment_size/hop（36/32/40），数值与官方一致——
//      即 trainer.cpp 的 y_hat_mel 用的就是这套口径；
//   5) autograd / 任意前导维 / 显式参数重载 / center=true 历史口径（仅回归）；
//   6) pitch_from_f0 / 帧对齐工具回归。
//
// 参考数据生成（voc 根目录，venv Python；运行本测试时不需要 RVC 仓库存在）：
//   gsv_cpp/out/pyenv/venv/Scripts/python.exe code/tools/ref/dump_train_features_ref.py
// 产物默认落 <voc>/out/ref/train_features；运行期参考目录查找顺序：
//   1) argv[1]  2) 环境变量 RVC_TRAIN_FEATURES_DIR  3) cwd/exe 附近的 out/ref/train_features。
//
// 窗精度说明（重要）：官方 mel_processing.py 的 hann 窗按 float32 创建（torch.hann_window(win)
// 再 .to(y.dtype)），其 1 ulp 级差异随 torch 版本/CPU 向量化实现变化，经 ln 在低能量 mel bin
// 放大到 ~1e-4~1e-3；C++ 采用 double 窗（官方公式的精确实现）。因此测试同时保留
// exact（公式真值）/ f32（官方实际跑批）两套参考，分别用 1e-5 与「官方噪声包络」判据。

#include "rvc/io/checkpoint.hpp"  // rvc::io::format_shape
#include "rvc/train/features.hpp"
#include "test_util.hpp"

#include <torch/nn/functional.h>
#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kReferenceTolerance = 1e-5;  // 官方 float64 口径（C++ 内部 float64）验收阈值

std::filesystem::path resolve_reference_dir(const char* argv0, int argc, char** argv) {
    if (argc > 1 && argv[1] != nullptr) {
        return std::filesystem::path(argv[1]);
    }
    if (const char* env = std::getenv("RVC_TRAIN_FEATURES_DIR"); env != nullptr && env[0] != '\0') {
        return std::filesystem::path(env);
    }
    std::vector<std::filesystem::path> candidates = {
        "out/ref/train_features",
        "../out/ref/train_features",
        "../../out/ref/train_features",
        // 兼容旧布局（RVC 仓库内 rvc_cpp 的 out/ref）；缺失时无害。
        "rvc_cpp/out/ref/train_features",
        "../rvc_cpp/out/ref/train_features",
        "../../rvc_cpp/out/ref/train_features",
        "Retrieval-based-Voice-Conversion-WebUI/rvc_cpp/out/ref/train_features",
        "../../Retrieval-based-Voice-Conversion-WebUI/rvc_cpp/out/ref/train_features",
    };
    if (argv0 != nullptr) {
        std::error_code error;
        const auto exe_dir = std::filesystem::absolute(argv0, error).parent_path();
        if (!error) {
            candidates.push_back(exe_dir / "../ref/train_features");
            candidates.push_back(exe_dir / "../../out/ref/train_features");
            candidates.push_back(exe_dir / "../../rvc_cpp/out/ref/train_features");
        }
    }
    for (const auto& candidate : candidates) {
        if (std::filesystem::exists(candidate / "params.json")) {
            return std::filesystem::absolute(candidate);
        }
    }
    return {};
}

std::vector<int64_t> read_shape(const std::filesystem::path& path) {
    std::ifstream stream(path);
    if (!stream) {
        throw std::runtime_error("无法打开 shape 文件：" + path.string());
    }
    std::vector<int64_t> shape;
    int64_t dim = 0;
    while (stream >> dim) {
        shape.push_back(dim);
    }
    if (shape.empty()) {
        throw std::runtime_error("shape 文件为空：" + path.string());
    }
    return shape;
}

/// 读取 float32 裸数据 + shape 文本，返回 CPU float32 张量。
torch::Tensor read_reference_tensor(const std::filesystem::path& dir, const std::string& name) {
    const auto shape = read_shape(dir / (name + ".shape"));
    int64_t numel = 1;
    for (const int64_t dim : shape) {
        numel *= dim;
    }
    const auto bin_path = dir / (name + ".bin");
    std::ifstream stream(bin_path, std::ios::binary | std::ios::ate);
    if (!stream) {
        throw std::runtime_error("无法打开二进制文件：" + bin_path.string());
    }
    const auto bytes = static_cast<std::streamsize>(stream.tellg());
    stream.seekg(0);
    if (bytes != static_cast<std::streamsize>(numel * static_cast<int64_t>(sizeof(float)))) {
        throw std::runtime_error("参考数据大小不符：" + bin_path.string());
    }
    std::vector<float> data(static_cast<size_t>(numel));
    stream.read(reinterpret_cast<char*>(data.data()), bytes);
    return torch::from_blob(data.data(), shape, torch::TensorOptions().dtype(torch::kFloat32)).clone();
}

bool same_shape(const torch::Tensor& tensor, std::initializer_list<int64_t> expected) {
    if (tensor.dim() != static_cast<int64_t>(expected.size())) {
        return false;
    }
    int64_t axis = 0;
    for (const int64_t dim : expected) {
        if (tensor.size(axis) != dim) {
            return false;
        }
        ++axis;
    }
    return true;
}

std::string shape_text(const torch::Tensor& tensor) {
    return rvc::io::format_shape(tensor);
}

/// 官方 configs 的每个采样率期望参数（同时也是测试断言，独立于参考文件）。
struct SampleRateCase {
    int64_t sample_rate;
    int64_t n_fft;
    int64_t win_length;
    int64_t hop_length;
    int64_t n_mels;
    double fmax;
    const char* version;      // 48k v2 / 40k v1 / 32k v2（官方 configs 对应文件）
    int64_t segment_samples;  // train.segment_size
    int64_t segment_frames;   // segment_size // hop
};

constexpr SampleRateCase kCases[] = {
    {48000, 2048, 2048, 480, 128, 24000.0, "v2", 17280, 36},
    {40000, 2048, 2048, 400, 125, 20000.0, "v1", 12800, 32},
    {32000, 1024, 1024, 320, 80, 16000.0, "v2", 12800, 40},
};

std::string rate_suffix(int64_t sample_rate) {
    return std::to_string(sample_rate / 1000) + "k";
}

/// 调试用：设置 RVC_TRAIN_FEATURES_DUMP=<dir> 时，把 C++ 计算的 mel 落盘（float32 裸数据 + shape），
/// 便于用 Python 逐帧/逐 bin 定位差异（不影响正常测试）。
void dump_tensor_if_requested(const std::string& name, const torch::Tensor& tensor) {
    const char* dir_env = std::getenv("RVC_TRAIN_FEATURES_DUMP");
    if (dir_env == nullptr || dir_env[0] == '\0') {
        return;
    }
    const std::filesystem::path dir{dir_env};
    std::error_code error;
    std::filesystem::create_directories(dir, error);
    const auto cpu = tensor.detach().to(torch::kCPU).to(torch::kFloat32).contiguous();
    const auto bin_path = dir / (name + ".bin");
    std::ofstream stream(bin_path, std::ios::binary | std::ios::trunc);
    stream.write(static_cast<const char*>(cpu.data_ptr()),
                 static_cast<std::streamsize>(cpu.numel() * static_cast<int64_t>(sizeof(float))));
    std::ofstream shape((dir / (name + ".shape")).string(), std::ios::binary | std::ios::trunc);
    shape << cpu.dim() << '\n';
    for (const int64_t dim : cpu.sizes()) {
        shape << dim << ' ';
    }
    shape << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    const auto reference_dir = resolve_reference_dir(argc > 0 ? argv[0] : nullptr, argc, argv);
    if (reference_dir.empty()) {
        std::printf("[FATAL] 找不到参考数据目录（params.json）。\n");
        std::printf("        在 voc 根目录运行（gsv_cpp venv Python）：\n");
        std::printf("        gsv_cpp/out/pyenv/venv/Scripts/python.exe "
                    "code/tools/ref/dump_train_features_ref.py\n");
        std::printf("        或设置环境变量 RVC_TRAIN_FEATURES_DIR 指向 out/ref/train_features。\n");
        return 2;
    }
    std::printf("[ref] 参考数据目录：%s\n", reference_dir.string().c_str());

    rvc::test::Report report;
    int extra_failures = 0;
    auto check_true = [&extra_failures](const std::string& name, bool ok, const std::string& detail) {
        std::printf("[%s] %-30s %s\n", ok ? "PASS" : "FAIL", name.c_str(), detail.c_str());
        if (!ok) {
            ++extra_failures;
        }
    };
    // 官方 as-run float32 参考（实际训练口径：float32 窗 + float32 FFT）与 C++（精确公式）的对比：
    // fp32 窗/FFT 的舍入在 ln 低能量 bin 会被放大到 ~3.5e-4，任何独立实现都无法逐位对齐；
    // 判据 = 「C++ 与官方 f32 的差异 <= 官方 f32 相对精确公式（double 窗 + double FFT）的噪声 + 1e-5」，
    // 即 C++ 落在官方 float32 实现自身的噪声包络内。
    auto check_against_official_f32 = [&](const std::string& name, const torch::Tensor& actual,
                                          const torch::Tensor& official_f32,
                                          const torch::Tensor& official_exact) {
        double f32_noise = 0.0;
        double cpp_vs_f32 = 0.0;
        double mean_abs = 0.0;
        try {
            f32_noise = rvc::test::compare_tensors(official_f32, official_exact).max_abs;
            const auto stats = rvc::test::compare_tensors(actual, official_f32);
            cpp_vs_f32 = stats.max_abs;
            mean_abs = stats.mean_abs;
        } catch (const std::exception& error) {
            check_true(name, false, error.what());
            return;
        }
        const bool ok = cpp_vs_f32 <= f32_noise + kReferenceTolerance;
        check_true(name, ok,
                   "cpp_vs_f32=" + std::to_string(cpp_vs_f32) + " 官方f32噪声=" +
                       std::to_string(f32_noise) + " mean=" + std::to_string(mean_abs) +
                       "（判据 <= 噪声+1e-5）");
    };

    // ========================================================================
    // 1) 官方 configs 参数表 + 训练段长表
    // ========================================================================
    for (const auto& test_case : kCases) {
        const std::string suffix = rate_suffix(test_case.sample_rate);
        const auto params = rvc::train::training_mel_params_for_sample_rate(test_case.sample_rate);
        check_true("params_" + suffix,
                   params.sample_rate == test_case.sample_rate &&
                       params.n_fft == test_case.n_fft &&
                       params.win_length == test_case.win_length &&
                       params.hop_length == test_case.hop_length &&
                       params.n_mels == test_case.n_mels && params.fmin == 0.0 &&
                       params.fmax == test_case.fmax,
                   "n_fft=" + std::to_string(params.n_fft) + " win=" +
                       std::to_string(params.win_length) + " hop=" + std::to_string(params.hop_length) +
                       " n_mels=" + std::to_string(params.n_mels) + " fmax=" +
                       std::to_string(params.fmax));
        // 旧名字 mel_params_for_sample_rate 必须与训练口径一致（不允许两套参数）。
        const auto legacy_params = rvc::train::mel_params_for_sample_rate(test_case.sample_rate);
        check_true("legacy_params_" + suffix,
                   legacy_params.n_fft == params.n_fft &&
                       legacy_params.hop_length == params.hop_length &&
                       legacy_params.win_length == params.win_length &&
                       legacy_params.n_mels == params.n_mels &&
                       legacy_params.fmax == params.fmax &&
                       legacy_params.fmin == params.fmin,
                   "与 training_mel_params 完全一致");
        check_true("segment_" + suffix,
                   rvc::train::training_segment_size_samples(test_case.sample_rate,
                                                            test_case.version) ==
                           test_case.segment_samples &&
                       test_case.segment_samples / test_case.hop_length == test_case.segment_frames,
                   "segment_size=" + std::to_string(test_case.segment_samples) + " → " +
                       std::to_string(test_case.segment_frames) + " 帧 @" +
                       std::to_string(test_case.hop_length));
    }
    // 48k v1 / 缺省版本（v2）分支；32k v1/v2 同值。
    check_true("segment_48k_v1", rvc::train::training_segment_size_samples(48000, "v1") == 11520,
               "11520 样本 → 24 帧");
    check_true("segment_48k_default_v2", rvc::train::training_segment_size_samples(48000, "") == 17280,
               "缺省按 v2 → 17280 样本 → 36 帧");
    check_true("segment_32k_v1_same", rvc::train::training_segment_size_samples(32000, "v1") == 12800,
               "32k v1 也是 12800");
    {
        bool threw = false;
        try {
            (void)rvc::train::training_segment_size_samples(44100, "v2");
        } catch (const std::exception&) {
            threw = true;
        }
        check_true("segment_unsupported_sr", threw, "44100 无官方 configs → 报错");
    }

    // ========================================================================
    // 2/3/4) 每个采样率：mel basis、整段 mel、训练段长切片 mel
    // ========================================================================
    for (const auto& test_case : kCases) {
        const std::string suffix = rate_suffix(test_case.sample_rate);
        const auto params = rvc::train::training_mel_params_for_sample_rate(test_case.sample_rate);
        std::printf("\n---- %lld Hz（%s，官方 configs/%s/%s.json）----\n",
                    static_cast<long long>(test_case.sample_rate), suffix.c_str(),
                    test_case.version, suffix.c_str());

        // ---- 2) mel_filterbank vs librosa（n_fft/n_mels 按官方 configs）----
        const auto basis_expected = read_reference_tensor(reference_dir, "mel_basis_ref_" + suffix);
        const auto basis = rvc::train::mel_filterbank(test_case.sample_rate, test_case.n_fft,
                                                      test_case.n_mels, 0.0, test_case.fmax);
        check_true("basis_shape_" + suffix,
                   same_shape(basis, {test_case.n_mels, test_case.n_fft / 2 + 1}),
                   shape_text(basis) + " vs " + shape_text(basis_expected));
        report.check("basis_" + suffix, basis, basis_expected, 1e-6);

        // ---- 3) 整段 mel（center=False 官方口径）----
        const torch::Tensor audio = read_reference_tensor(reference_dir, "audio_" + suffix);  // [N]
        const torch::Tensor mel_f32 = read_reference_tensor(reference_dir, "mel_ref_f32_" + suffix);
        const torch::Tensor mel_f64 = read_reference_tensor(reference_dir, "mel_ref_f64_" + suffix);
        const torch::Tensor mel_exact =
            read_reference_tensor(reference_dir, "mel_ref_exact_" + suffix);
        const int64_t expected_frames = audio.numel() / test_case.hop_length;
        const torch::Tensor input = audio.unsqueeze(0);  // [1, N]
        const torch::Tensor mel = rvc::train::log_mel_spectrogram(input, params);
        dump_tensor_if_requested("cpp_mel_" + suffix, mel);
        // 调试：同一 torch 版本下按官方公式逐段重算（pad → hann → stft → sqrt(+2e-7) → mel → ln），
        // 用来区分「C++ 实现差异」与「torch 版本 FFT 差异」。
        // 独立重算官方公式（同一 torch 版本），作为默认回归项：库实现必须与它逐位一致
        // （输出 float32 后 max_abs == 0）；只有 RVC_TRAIN_FEATURES_DUMP 时才落盘中间量。
        try {
            const bool dump_debug = std::getenv("RVC_TRAIN_FEATURES_DUMP") != nullptr;
            if (dump_debug) std::printf("[debug] %s: 重算官方公式 ...\n", suffix.c_str());
            const auto audio64 = audio.to(torch::kFloat64).unsqueeze(0);
            const int64_t pad = (test_case.n_fft - test_case.hop_length) / 2;
            const auto padded = torch::nn::functional::pad(
                                    audio64.unsqueeze(1),
                                    torch::nn::functional::PadFuncOptions({pad, pad})
                                        .mode(torch::kReflect))
                                    .squeeze(1);
            const auto window =
                torch::hann_window(test_case.win_length, /*periodic=*/true,
                                   torch::TensorOptions().dtype(torch::kFloat64));
            const auto spectrum = torch::stft(padded, test_case.n_fft, test_case.hop_length,
                                              test_case.win_length, window, /*center=*/false,
                                              "reflect", /*normalized=*/false, /*onesided=*/true,
                                              /*return_complex=*/true);
            const auto magnitude =
                torch::sqrt(torch::real(spectrum).pow(2) + torch::imag(spectrum).pow(2) + 2e-7);
            const auto basis64 =
                rvc::train::mel_filterbank(test_case.sample_rate, test_case.n_fft,
                                           test_case.n_mels, 0.0, test_case.fmax)
                    .to(torch::kFloat64);
            const auto manual_mel = torch::log(torch::matmul(basis64, magnitude).clamp_min(2e-6));
            if (dump_debug) {
                dump_tensor_if_requested("cpp_hann_" + suffix, window);
                dump_tensor_if_requested("cpp_padded_" + suffix, padded);
                dump_tensor_if_requested("cpp_mag_" + suffix, magnitude);
                dump_tensor_if_requested("cpp_manual_mel_" + suffix, manual_mel);
            }
            // 库输出是 float32（audio.dtype），manual 是 double；转 float32 后应逐位一致，
            // 说明「库实现 == 官方公式（同一 torch 版本）」。
            report.check("cpp_manual_matches_lib_" + suffix, mel,
                         manual_mel.to(torch::kFloat32), 0.0);
        } catch (const std::exception& error) {
            std::printf("[debug][ERROR] %s\n", error.what());
        }
        check_true("mel_frames_" + suffix,
                   same_shape(mel, {1, test_case.n_mels, expected_frames}),
                   shape_text(mel) + "（期望帧数 floor(N/hop)=" +
                       std::to_string(expected_frames) + "，N=" + std::to_string(audio.numel()) +
                       " hop=" + std::to_string(test_case.hop_length) + "）");
        // a. 官方 mel_spectrogram_torch 精确公式（double 窗 + double 输入）——验收主判据 <= 1e-5
        report.check("mel_vs_official_exact_" + suffix, mel, mel_exact.unsqueeze(0),
                     kReferenceTolerance);
        // b. 官方 as-run float32（float32 窗 + float32 FFT）：C++ 应落在官方自身 fp32 噪声包络内
        check_against_official_f32("mel_vs_official_f32_" + suffix, mel, mel_f32.unsqueeze(0),
                                   mel_exact.unsqueeze(0));
        {
            const auto official_noise =
                rvc::test::compare_tensors(mel_f32, mel_exact);
            const auto f32_vs_f64 = rvc::test::compare_tensors(mel_f32, mel_f64);
            std::printf("[info] %s 官方 f32↔f64(同窗)=%.3e f32↔exact=%.3e（官方自身 fp32 噪声）\n",
                        suffix.c_str(), f32_vs_f64.max_abs, official_noise.max_abs);
        }

        // center=true 只是历史调试口径：帧数 = 1 + N/hop，不再与官方对拍。
        const torch::Tensor legacy_mel = rvc::train::log_mel_spectrogram(input, params, /*center=*/true);
        check_true("mel_center_true_" + suffix,
                   same_shape(legacy_mel, {1, test_case.n_mels, 1 + audio.numel() / test_case.hop_length}),
                   shape_text(legacy_mel) + "（历史口径 1+floor(N/hop)）");

        // ---- 4) 训练段长切片（模拟 y_hat）：帧数 = segment_size/hop，数值与官方一致 ----
        const torch::Tensor yhat_audio =
            read_reference_tensor(reference_dir, "yhat_audio_" + suffix);  // [segment_samples]
        const torch::Tensor yhat_f32 =
            read_reference_tensor(reference_dir, "yhat_mel_ref_f32_" + suffix);
        const torch::Tensor yhat_f64 =
            read_reference_tensor(reference_dir, "yhat_mel_ref_f64_" + suffix);
        const torch::Tensor yhat_exact =
            read_reference_tensor(reference_dir, "yhat_mel_ref_exact_" + suffix);
        const torch::Tensor yhat_mel =
            rvc::train::log_mel_spectrogram(yhat_audio.unsqueeze(0), params);
        dump_tensor_if_requested("cpp_yhat_mel_" + suffix, yhat_mel);
        check_true("yhat_frames_" + suffix,
                   yhat_audio.numel() == test_case.segment_samples &&
                       same_shape(yhat_mel, {1, test_case.n_mels, test_case.segment_frames}),
                   "samples=" + std::to_string(yhat_audio.numel()) + " " + shape_text(yhat_mel) +
                       "（官方 segment_size=" + std::to_string(test_case.segment_samples) +
                       " → " + std::to_string(test_case.segment_frames) + " 帧）");
        report.check("yhat_mel_vs_official_exact_" + suffix, yhat_mel,
                     yhat_exact.unsqueeze(0), kReferenceTolerance);
        check_against_official_f32("yhat_mel_vs_official_f32_" + suffix, yhat_mel,
                                   yhat_f32.unsqueeze(0), yhat_exact.unsqueeze(0));
    }

    // ========================================================================
    // 5) autograd / 多前导维 / 显式参数重载（48k）
    // ========================================================================
    const auto params_48k = rvc::train::training_mel_params_for_sample_rate(48000);
    const torch::Tensor audio_48k = read_reference_tensor(reference_dir, "audio_48k");  // [N]

    // 显式参数重载与 MelParams 版本完全一致。
    const torch::Tensor mel_48k = rvc::train::log_mel_spectrogram(audio_48k.unsqueeze(0), params_48k);
    report.check("log_mel_explicit_48k",
                 rvc::train::log_mel_spectrogram(audio_48k.unsqueeze(0), 48000, 2048, 480, 2048, 128),
                 mel_48k, 0.0);

    // [..., N] 任意前导维：等长切片 reshape 成 [2,3,chunk] 后计算，形状保持，
    // 且每段数值与单独计算该段完全一致（同一 float64 路径，逐位相等）。
    const int64_t chunk_samples = audio_48k.size(0) / 6;  // 384000 / 6 = 64000 → 133 帧 @480
    const torch::Tensor multi = audio_48k.reshape({2, 3, chunk_samples});
    const torch::Tensor multi_mel = rvc::train::log_mel_spectrogram(multi, params_48k);
    check_true("mel_multi_dim_shape",
               same_shape(multi_mel, {2, 3, 128, chunk_samples / 480}),
               shape_text(multi_mel));
    const torch::Tensor chunk_one =
        rvc::train::log_mel_spectrogram(audio_48k.slice(0, 0, chunk_samples).unsqueeze(0), params_48k);
    report.check("mel_multi_dim_values", multi_mel.select(0, 0).select(0, 0), chunk_one.squeeze(0), 0.0);

    // autograd：mel.sum().backward() → audio 梯度 finite 且非零。
    {
        torch::Tensor grad_audio =
            audio_48k.slice(0, 0, 16384).unsqueeze(0).clone();  // 16384 样本 → 34 帧
        grad_audio.set_requires_grad(true);
        const torch::Tensor grad_mel = rvc::train::log_mel_spectrogram(grad_audio, params_48k);
        check_true("autograd_mel_requires_grad", grad_mel.requires_grad(), "mel.requires_grad=true");
        check_true("autograd_mel_shape", same_shape(grad_mel, {1, 128, 16384 / 480}),
                   shape_text(grad_mel));
        torch::Tensor loss = grad_mel.sum();
        loss.backward();
        const torch::Tensor grad = grad_audio.grad();
        const bool grad_ok = grad.defined() && grad.sizes() == grad_audio.sizes() &&
                             torch::isfinite(grad).all().item<bool>() &&
                             grad.abs().max().item<double>() > 0.0;
        check_true("autograd_grad", grad_ok,
                   grad.defined() ? ("finite=" +
                                     std::string(torch::isfinite(grad).all().item<bool>() ? "true" : "false") +
                                     " max=" + std::to_string(grad.abs().max().item<double>()))
                                  : "grad 未定义");
    }

    // 短音频边界：reflect pad 要求 N > pad；过短应报错而不是越界读。
    {
        bool threw = false;
        try {
            (void)rvc::train::log_mel_spectrogram(
                torch::zeros({1, 100}, torch::TensorOptions().dtype(torch::kFloat32)), params_48k);
        } catch (const std::exception&) {
            threw = true;
        }
        check_true("short_audio_guard", threw, "N=100 <= pad=784 → 报错");
    }

    // ========================================================================
    // 6) pitch_from_f0：与 infer/vc/pipeline.py 公式参考一致
    // ========================================================================
    struct PitchCase {
        std::vector<float> f0;
        std::vector<int64_t> coarse;
        std::vector<float> fine;
    };
    const std::vector<PitchCase> pitch_cases = {
        {{0, 0, 100, 1100, 50, 300.5F, 0, 55, 2000, 49.9F, 700, 0},
         {20, 20, 20, 255, 1, 85, 47, 3, 255, 1, 182, 182},
         {100.0F, 100.0F, 100.0F, 1100.0F, 50.0F, 300.5F, 177.75F, 55.0F, 2000.0F, 49.900001525878906F,
          700.0F, 700.0F}},
        {{120, 130, 140, 150}, {27, 30, 34, 37}, {120.0F, 130.0F, 140.0F, 150.0F}},
        {{0, 0, 0}, {1, 1, 1}, {0.0F, 0.0F, 0.0F}},
        {{0, 220.25F, 0, 0, 330.75F, 0},
         {60, 60, 72, 83, 93, 93},
         {220.25F, 220.25F, 257.0833435058594F, 293.9166564941406F, 330.75F, 330.75F}},
    };
    for (size_t case_index = 0; case_index < pitch_cases.size(); ++case_index) {
        const auto& test_case = pitch_cases[case_index];
        const auto pair = rvc::train::pitch_from_f0(test_case.f0);
        const int64_t frames = static_cast<int64_t>(test_case.f0.size());
        const std::string suffix = std::to_string(case_index);
        check_true("pitch_shape_" + suffix,
                   same_shape(pair.coarse, {1, 1, frames}) && same_shape(pair.fine, {1, 1, frames}) &&
                       pair.coarse.scalar_type() == torch::kLong && pair.fine.scalar_type() == torch::kFloat32,
                   "coarse " + shape_text(pair.coarse) + " long / fine " +
                       shape_text(pair.fine) + " float32");
        const torch::Tensor expected_coarse =
            torch::from_blob(const_cast<int64_t*>(test_case.coarse.data()), {1, 1, frames},
                             torch::TensorOptions().dtype(torch::kLong))
                .clone();
        const torch::Tensor expected_fine =
            torch::from_blob(const_cast<float*>(test_case.fine.data()), {1, 1, frames},
                             torch::TensorOptions().dtype(torch::kFloat32))
                .clone();
        report.check("pitch_coarse_" + suffix, pair.coarse.to(torch::kFloat32),
                     expected_coarse.to(torch::kFloat32), 0.0);
        report.check("pitch_fine_" + suffix, pair.fine, expected_fine, 1e-4);
    }

    // ========================================================================
    // 7) 帧对齐工具（hubert 50Hz → 100Hz 截断）
    // ========================================================================
    const torch::Tensor feats =
        torch::tensor({{{1.0F, 2.0F}, {3.0F, 4.0F}, {5.0F, 6.0F}}});  // [1,3,2]
    const torch::Tensor expected_up = torch::tensor(
        {{{1.0F, 2.0F}, {1.0F, 2.0F}, {3.0F, 4.0F}, {3.0F, 4.0F}, {5.0F, 6.0F}, {5.0F, 6.0F}}});  // [1,6,2]
    const torch::Tensor upsampled = rvc::train::upsample_feats_2x(feats);
    check_true("upsample_shape", same_shape(upsampled, {1, 6, 2}), shape_text(upsampled));
    report.check("upsample_values", upsampled, expected_up, 0.0);

    const torch::Tensor aligned = rvc::train::align_feats_to_spec(feats, 4);
    check_true("align_shape", same_shape(aligned, {1, 4, 2}), shape_text(aligned));
    report.check("align_values", aligned, expected_up.slice(1, 0, 4), 0.0);
    const torch::Tensor aligned_over = rvc::train::align_feats_to_spec(feats, 32);
    check_true("align_keep", same_shape(aligned_over, {1, 6, 2}), shape_text(aligned_over));

    const torch::Tensor pitch_like =
        torch::arange(10, torch::TensorOptions().dtype(torch::kFloat32)).reshape({1, 1, 10});
    const torch::Tensor truncated = rvc::train::truncate_frames(pitch_like, 7, /*dim=*/2);
    check_true("truncate_shape", same_shape(truncated, {1, 1, 7}), shape_text(truncated));
    const torch::Tensor truncated_same = rvc::train::truncate_frames(truncated, 32, /*dim=*/2);
    check_true("truncate_keep", same_shape(truncated_same, {1, 1, 7}), shape_text(truncated_same));

    const int total_failures = report.failures() + extra_failures;
    std::printf("\n[summary] 失败 %d 项（%s）\n", total_failures,
                total_failures == 0 ? "全部通过" : "存在差异");
    return total_failures == 0 ? 0 : 1;
}
