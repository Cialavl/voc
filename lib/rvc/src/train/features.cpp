#include "rvc/train/features.hpp"

#include <torch/nn/functional.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rvc::train {
namespace {

// ---------------------------------------------------------------------------
// librosa Slaney mel 刻度（librosa.filters.mel 默认 htk=False）
// ---------------------------------------------------------------------------

double hz_to_mel_slaney(double hz) {
    constexpr double kFmin = 0.0;
    constexpr double kFSp = 200.0 / 3.0;
    constexpr double kMinLogHz = 1000.0;
    const double min_log_mel = (kMinLogHz - kFmin) / kFSp;
    const double logstep = std::log(6.4) / 27.0;
    if (hz >= kMinLogHz) {
        return min_log_mel + std::log(hz / kMinLogHz) / logstep;
    }
    return (hz - kFmin) / kFSp;
}

double mel_to_hz_slaney(double mel) {
    constexpr double kFmin = 0.0;
    constexpr double kFSp = 200.0 / 3.0;
    constexpr double kMinLogHz = 1000.0;
    const double min_log_mel = (kMinLogHz - kFmin) / kFSp;
    const double logstep = std::log(6.4) / 27.0;
    if (mel >= min_log_mel) {
        return kMinLogHz * std::exp(logstep * (mel - min_log_mel));
    }
    return kFmin + kFSp * mel;
}

std::string mel_cache_key(int64_t sample_rate, int64_t n_fft, int64_t n_mels, double fmin, double fmax) {
    std::ostringstream stream;
    stream.precision(17);
    stream << sample_rate << '|' << n_fft << '|' << n_mels << '|' << fmin << '|' << fmax;
    return stream.str();
}

/// 复刻 librosa.filters.mel(sr, n_fft, n_mels, fmin, fmax, htk=False, norm="slaney")：
/// 三角权重 + slaney 面积归一化；中间量 float64，权重先写 float32 再乘 enorm（与 librosa
/// 0.10.2 的运算顺序一致，参考环境里已验证逐位相同）。返回 CPU float32 [n_mels, n_fft/2+1]。
torch::Tensor build_mel_basis(int64_t sample_rate,
                              int64_t n_fft,
                              int64_t n_mels,
                              double fmin,
                              double fmax) {
    const int64_t n_freq = n_fft / 2 + 1;
    const int64_t n_mel_f = n_mels + 2;
    const double min_mel = hz_to_mel_slaney(fmin);
    const double max_mel = hz_to_mel_slaney(fmax);
    std::vector<double> mel_freq(static_cast<size_t>(n_mel_f));
    const double mel_step = (max_mel - min_mel) / static_cast<double>(n_mel_f - 1);
    for (int64_t i = 0; i < n_mel_f; ++i) {
        mel_freq[static_cast<size_t>(i)] = mel_to_hz_slaney(min_mel + static_cast<double>(i) * mel_step);
    }
    // np.linspace 的末端强制取 stop。
    mel_freq[static_cast<size_t>(n_mel_f - 1)] = mel_to_hz_slaney(max_mel);

    // np.fft.rfftfreq(n_fft, 1 / sample_rate)：k * (1 / (n_fft * (1 / sample_rate)))，float64。
    std::vector<double> fft_freq(static_cast<size_t>(n_freq));
    const double sample_period = 1.0 / static_cast<double>(sample_rate);
    const double bin_width = 1.0 / (static_cast<double>(n_fft) * sample_period);
    for (int64_t k = 0; k < n_freq; ++k) {
        fft_freq[static_cast<size_t>(k)] = static_cast<double>(k) * bin_width;
    }

    torch::Tensor basis = torch::empty({n_mels, n_freq}, torch::TensorOptions().dtype(torch::kFloat32));
    float* out = basis.data_ptr<float>();
    for (int64_t i = 0; i < n_mels; ++i) {
        const size_t index = static_cast<size_t>(i);
        const double lower_diff = mel_freq[index + 1] - mel_freq[index];
        const double upper_diff = mel_freq[index + 2] - mel_freq[index + 1];
        const double enorm = 2.0 / (mel_freq[index + 2] - mel_freq[index]);
        for (int64_t k = 0; k < n_freq; ++k) {
            const double freq = fft_freq[static_cast<size_t>(k)];
            const double lower = -(mel_freq[index] - freq) / lower_diff;
            const double upper = (mel_freq[index + 2] - freq) / upper_diff;
            const auto weight = static_cast<float>(std::max(0.0, std::min(lower, upper)));
            out[i * n_freq + k] = static_cast<float>(static_cast<double>(weight) * enorm);
        }
    }
    return basis;
}

/// mel 基缓存（CPU float32）。训练时每个 batch 都调用 log_mel，避免重复构造。
/// 返回的是缓存内的只读张量，调用方自行 .to(...)/.clone() 后再使用。
const torch::Tensor& cached_mel_basis(int64_t sample_rate,
                                      int64_t n_fft,
                                      int64_t n_mels,
                                      double fmin,
                                      double fmax) {
    static std::mutex mutex;
    static std::unordered_map<std::string, torch::Tensor> cache;
    const std::string key = mel_cache_key(sample_rate, n_fft, n_mels, fmin, fmax);
    std::lock_guard<std::mutex> lock(mutex);
    auto it = cache.find(key);
    if (it == cache.end()) {
        it = cache.emplace(key, build_mel_basis(sample_rate, n_fft, n_mels, fmin, fmax)).first;
    }
    return it->second;
}

double resolve_fmax(const MelParams& params) {
    return params.fmax > 0.0 ? params.fmax : static_cast<double>(params.sample_rate) / 2.0;
}

/// 官方 hann 窗的**高精度版本**：`torch.hann_window(win, periodic=True, dtype=float64)`。
///
/// 为什么不用官方 mel_processing.py 里原始写法 `torch.hann_window(win).to(y.dtype)`：
/// 那个窗按 **float32** 创建（0.5 - 0.5*cos 在 float32 下计算），其 1 ulp 级窗值差异（约 1e-7
/// 绝对误差，且随 torch 版本/CPU 向量化实现不同）经 ln 在低能量 mel bin 上会被放大到
/// ~1e-4（官方自身 float32↔float64 参考也差 3.5e-4），任何独立实现都无法对齐到 1e-5；
/// 官方 float32 生成/训练自身就带这个噪声。这里采用 double 窗 = 官方公式的精确数学实现，
/// 与「官方 float64 + double 窗」参考可对齐到 ~1e-7，并把 float32 窗噪声作为官方实现自身
/// 的噪声在测试里单独量化（见 test_train_features.cpp）。
torch::Tensor official_hann_window(int64_t win_length) {
    return torch::hann_window(win_length, /*periodic=*/true,
                              torch::TensorOptions().dtype(torch::kFloat64));
}

void validate_mel_params(const MelParams& params) {
    TORCH_CHECK(params.sample_rate > 0, "MelParams.sample_rate 必须为正，实际 ", params.sample_rate);
    TORCH_CHECK(params.n_fft > 0 && (params.n_fft % 2) == 0, "MelParams.n_fft 必须是正偶数，实际 ", params.n_fft);
    TORCH_CHECK(params.win_length > 0 && params.win_length <= params.n_fft,
                "MelParams.win_length 必须在 (0, n_fft] 内，实际 ", params.win_length, " / ", params.n_fft);
    TORCH_CHECK(params.hop_length > 0, "MelParams.hop_length 必须为正，实际 ", params.hop_length);
    TORCH_CHECK(params.n_mels > 0, "MelParams.n_mels 必须为正，实际 ", params.n_mels);
    TORCH_CHECK(params.fmin >= 0.0, "MelParams.fmin 必须 >= 0，实际 ", params.fmin);
    TORCH_CHECK(resolve_fmax(params) > params.fmin, "MelParams.fmax 必须大于 fmin");
}

}  // namespace

MelParams training_mel_params_for_sample_rate(int64_t sample_rate) {
    TORCH_CHECK(sample_rate > 0, "training_mel_params_for_sample_rate 需要正采样率，实际 ", sample_rate);
    MelParams params;
    params.sample_rate = sample_rate;
    // 官方 configs：32k（v1/v2）filter_length=1024；40k/48k filter_length=2048。
    params.n_fft = (sample_rate == 32000) ? 1024 : 2048;
    params.win_length = params.n_fft;  // 官方 win_length == filter_length
    // 官方 hop_length：32k=320、40k=400、48k=480（= sr/100，100 Hz 帧率）。
    params.hop_length = std::max<int64_t>(1, sample_rate / 100);
    // 官方 n_mel_channels：configs/v1/32k.json=80、v1/40k.json=125、v1|v2/48k.json=128。
    params.n_mels = (sample_rate == 32000) ? 80 : ((sample_rate == 40000) ? 125 : 128);
    params.fmin = 0.0;
    // 官方 configs 的 mel_fmax=null → librosa.filters.mel(fmax=None) 取 sr/2。
    params.fmax = static_cast<double>(sample_rate) / 2.0;
    return params;
}

int64_t training_segment_size_samples(int64_t sample_rate, const std::string& version) {
    TORCH_CHECK(sample_rate == 32000 || sample_rate == 40000 || sample_rate == 48000,
                "training_segment_size_samples: 官方 configs 只定义 32000/40000/48000 Hz，收到 ",
                sample_rate);
    // configs/v1/32k.json、v2/32k.json、v1/40k.json: train.segment_size = 12800。
    if (sample_rate == 32000 || sample_rate == 40000) {
        return 12800;
    }
    // configs/v1/48k.json: 11520（24 帧 @480）；configs/v2/48k.json: 17280（36 帧 @480）。
    return version == "v1" ? 11520 : 17280;
}

MelParams mel_params_for_sample_rate(int64_t sample_rate) {
    // 旧名字保留给特征调试/测试；预设与训练口径完全一致，避免两套参数各说各话。
    return training_mel_params_for_sample_rate(sample_rate);
}

torch::Tensor mel_filterbank(int64_t sample_rate,
                             int64_t n_fft,
                             int64_t n_mels,
                             double fmin,
                             double fmax) {
    TORCH_CHECK(sample_rate > 0 && n_fft > 0 && n_mels > 0,
                "mel_filterbank 需要正的 sample_rate / n_fft / n_mels");
    const double resolved_fmax = fmax > 0.0 ? fmax : static_cast<double>(sample_rate) / 2.0;
    TORCH_CHECK(fmin >= 0.0 && resolved_fmax > fmin, "mel_filterbank 需要 0 <= fmin < fmax");
    return cached_mel_basis(sample_rate, n_fft, n_mels, fmin, resolved_fmax).clone();
}

torch::Tensor log_mel_spectrogram(const torch::Tensor& audio, const MelParams& params, bool center) {
    validate_mel_params(params);
    TORCH_CHECK(audio.dim() >= 1, "log_mel_spectrogram 需要 [..., N] 的音频，实际 dim=", audio.dim());
    TORCH_CHECK(audio.is_floating_point(), "log_mel_spectrogram 需要浮点音频，实际 dtype=", audio.scalar_type());
    const int64_t n_samples = audio.size(-1);
    TORCH_CHECK(n_samples > 0, "log_mel_spectrogram 需要非空音频");

    // 官方 train/mel_processing.py::spectrogram_torch 的训练口径（center=False）：
    //   y = F.pad(y, (int((n_fft-hop)/2), int((n_fft-hop)/2)), mode="reflect")
    //   spec = torch.stft(y, n_fft, hop, win, hann, center=False, ...)
    // 帧数 = 1 + floor((N + 2*pad - n_fft)/hop) = floor(N/hop)，无半帧偏移。
    // center=true 是历史调试口径（torch.stft center=True，不做手工 pad），不属于官方训练公式。
    int64_t pad = 0;
    if (!center) {
        pad = (params.n_fft - params.hop_length) / 2;
        TORCH_CHECK(pad >= 0, "center=false 需要 n_fft >= hop，实际 ", params.n_fft, " < ", params.hop_length);
        // F.pad(mode="reflect") 要求 pad < N；满足时方形窗至少能覆盖一帧。
        TORCH_CHECK(n_samples > pad,
                    "center=false 的 reflect pad=", pad, " 需要音频长度 > pad，实际 ", n_samples);
    } else {
        TORCH_CHECK(n_samples > params.n_fft / 2,
                    "center=true 需要音频长度 > n_fft/2（reflect 填充），实际 ", n_samples, " <= ",
                    params.n_fft / 2);
    }

    // [..., N] → [batch, N]，stft 后再 reshape 回 [..., n_mels, frames]。
    int64_t batch = 1;
    for (int64_t i = 0; i + 1 < audio.dim(); ++i) {
        batch *= audio.size(i);
    }
    torch::Tensor flat = audio.reshape({batch, n_samples});

    // 内部固定 float64：参考端（Python float64）与本实现只有前端可能因 float32 FFT 舍入
    // 在低能量 bin 上产生 >1e-3 的 ln 域差异；float64 计算后与参考可对齐到 ~1e-6。
    // 全程是 autograd 可导算子（.to 的精度提升/回写都会正确传递梯度）。
    flat = flat.to(torch::kFloat64);
    if (!center && pad > 0) {
        flat = torch::nn::functional::pad(
                   flat.unsqueeze(1),
                   torch::nn::functional::PadFuncOptions({pad, pad}).mode(torch::kReflect))
                   .squeeze(1);
    }
    // 窗：官方公式的精确实现（double），说明见 official_hann_window() 注释。
    const torch::Tensor window = official_hann_window(params.win_length).to(flat.options());
    const torch::Tensor spectrum = torch::stft(flat, params.n_fft, params.hop_length, params.win_length,
                                               window, center, "reflect", /*normalized=*/false,
                                               /*onesided=*/true, /*return_complex=*/true);
    // 官方：spec = sqrt(re² + im² + 2e-7)（不是 1e-9）。
    const torch::Tensor magnitude =
        torch::sqrt(torch::real(spectrum).pow(2) + torch::imag(spectrum).pow(2) + 2e-7);

    // mel 基缓存是 CPU float32（librosa 同款）；转换到计算 dtype/设备后再乘。
    const torch::Tensor basis =
        cached_mel_basis(params.sample_rate, params.n_fft, params.n_mels, params.fmin, resolve_fmax(params))
            .to(flat.options());
    const torch::Tensor mel = torch::matmul(basis, magnitude);  // [batch, n_mels, frames]

    // 官方 train/mel_processing.py::dynamic_range_compression_torch：ln(clamp(mel, min=2e-6))。
    const torch::Tensor log_mel = torch::log(mel.clamp_min(2e-6));

    std::vector<int64_t> out_sizes;
    out_sizes.reserve(static_cast<size_t>(audio.dim()) + 1);
    for (int64_t i = 0; i + 1 < audio.dim(); ++i) {
        out_sizes.push_back(audio.size(i));
    }
    out_sizes.push_back(params.n_mels);
    out_sizes.push_back(log_mel.size(-1));
    return log_mel.to(audio.scalar_type()).reshape(out_sizes);
}

torch::Tensor log_mel_spectrogram(const torch::Tensor& audio,
                                  int64_t sample_rate,
                                  int64_t n_fft,
                                  int64_t hop_length,
                                  int64_t win_length,
                                  int64_t n_mels,
                                  bool center) {
    MelParams params;
    params.sample_rate = sample_rate;
    params.n_fft = n_fft;
    params.hop_length = hop_length;
    params.win_length = win_length;
    params.n_mels = n_mels;
    params.fmin = 0.0;
    params.fmax = static_cast<double>(sample_rate) / 2.0;
    return log_mel_spectrogram(audio, params, center);
}

PitchPair pitch_from_f0(const std::vector<float>& f0_hz) {
    const int64_t frames = static_cast<int64_t>(f0_hz.size());
    TORCH_CHECK(frames > 0, "pitch_from_f0 需要非空 f0 序列");

    std::vector<double> f0(f0_hz.begin(), f0_hz.end());

    // 1) 清音帧（f0 == 0）按相邻 voiced 帧线性插值；np.interp 语义：端点用最近值钳制。
    //    全清音时不插值（pipeline 里 np.interp 对空 xp 抛异常被 try/except 吞掉）。
    std::vector<int64_t> voiced;
    voiced.reserve(f0.size());
    for (int64_t i = 0; i < frames; ++i) {
        if (f0[static_cast<size_t>(i)] != 0.0) {
            voiced.push_back(i);
        }
    }
    if (!voiced.empty()) {
        for (int64_t i = 0; i < frames; ++i) {
            if (f0[static_cast<size_t>(i)] != 0.0) {
                continue;
            }
            const auto it = std::lower_bound(voiced.begin(), voiced.end(), i);
            if (it == voiced.begin()) {
                f0[static_cast<size_t>(i)] = f0[static_cast<size_t>(voiced.front())];
            } else if (it == voiced.end()) {
                f0[static_cast<size_t>(i)] = f0[static_cast<size_t>(voiced.back())];
            } else {
                const int64_t left = *(it - 1);
                const int64_t right = *it;
                const double slope =
                    (f0[static_cast<size_t>(right)] - f0[static_cast<size_t>(left)]) /
                    static_cast<double>(right - left);
                f0[static_cast<size_t>(i)] = slope * static_cast<double>(i - left) + f0[static_cast<size_t>(left)];
            }
        }
    }

    // 2) coarse：f0 → mel 刻度 → [1, 255] → np.rint（round-half-to-even）。
    constexpr double kF0Min = 50.0;
    constexpr double kF0Max = 1100.0;
    const double f0_mel_min = 1127.0 * std::log(1.0 + kF0Min / 700.0);
    const double f0_mel_max = 1127.0 * std::log(1.0 + kF0Max / 700.0);
    std::vector<int64_t> coarse(static_cast<size_t>(frames));
    for (int64_t i = 0; i < frames; ++i) {
        double f0_mel = 1127.0 * std::log(1.0 + f0[static_cast<size_t>(i)] / 700.0);
        if (f0_mel > 0.0) {
            f0_mel = (f0_mel - f0_mel_min) * 254.0 / (f0_mel_max - f0_mel_min) + 1.0;
        }
        if (f0_mel <= 1.0) {
            f0_mel = 1.0;
        }
        if (f0_mel > 255.0) {
            f0_mel = 255.0;
        }
        coarse[static_cast<size_t>(i)] = static_cast<int64_t>(std::nearbyint(f0_mel));
    }

    PitchPair pair;
    pair.coarse = torch::empty({1, 1, frames}, torch::TensorOptions().dtype(torch::kLong));
    std::memcpy(pair.coarse.data_ptr<int64_t>(), coarse.data(), sizeof(int64_t) * static_cast<size_t>(frames));
    pair.fine = torch::empty({1, 1, frames}, torch::TensorOptions().dtype(torch::kFloat32));
    float* fine = pair.fine.data_ptr<float>();
    for (int64_t i = 0; i < frames; ++i) {
        fine[i] = static_cast<float>(f0[static_cast<size_t>(i)]);
    }
    return pair;
}

torch::Tensor upsample_feats_2x(const torch::Tensor& feats) {
    TORCH_CHECK(feats.dim() == 3, "upsample_feats_2x 需要 [B, T, C] 特征，实际 dim=", feats.dim());
    const torch::Tensor channels_last = feats.permute({0, 2, 1});  // [B, C, T]
    const torch::Tensor upsampled = torch::nn::functional::interpolate(
        channels_last,
        torch::nn::functional::InterpolateFuncOptions()
            .scale_factor(std::vector<double>{2.0})
            .mode(torch::kNearest));
    return upsampled.permute({0, 2, 1});  // [B, 2T, C]
}

torch::Tensor truncate_frames(const torch::Tensor& tensor, int64_t frames, int64_t dim) {
    TORCH_CHECK(frames >= 0, "truncate_frames 需要 frames >= 0，实际 ", frames);
    const int64_t ndim = tensor.dim();
    if (dim < 0) {
        dim += ndim;
    }
    TORCH_CHECK(dim >= 0 && dim < ndim, "truncate_frames 的 dim 越界：", dim, " / ", ndim);
    const int64_t take = std::min(frames, tensor.size(dim));
    return tensor.narrow(dim, 0, take);
}

torch::Tensor align_feats_to_spec(const torch::Tensor& feats, int64_t spec_frames) {
    TORCH_CHECK(feats.dim() == 3, "align_feats_to_spec 需要 [B, T, C] 特征，实际 dim=", feats.dim());
    return truncate_frames(upsample_feats_2x(feats), spec_frames, /*dim=*/1);
}

}  // namespace rvc::train
