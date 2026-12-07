#include "rvc/core/torchgate.hpp"
#include "../models/dml/torchgate_graph.hpp"

#include <torch/nn/functional.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// TorchGate 谱减降噪：官方 tools/torchgate/torchgate.py:8-285 的逐段 C++ 移植。
// 数值路径（float32、STFT 参数、mask 公式、平滑核、ISTFT）与官方逐行对应；
// 详见头文件与 docs/audit/wave2_realtime-gui.md 的逐段对照表。

namespace rvc::core {
namespace {

// torch.finfo(torch.float64).eps（官方 amp_to_db 默认 eps）。
constexpr double kAmplitudeEps = 2.220446049250313e-16;
// 官方 amp_to_db 默认 top_db=40。
constexpr double kTopDb = 40.0;

/// tools/torchgate/utils.py::linspace（endpoint=False 用 num+1 再砍尾）。
torch::Tensor linspace(double start, double stop, int64_t num, bool endpoint) {
    if (endpoint) {
        return torch::linspace(start, stop, num);
    }
    return torch::linspace(start, stop, num + 1).slice(0, 0, num);
}

/// tools/torchgate/utils.py::amp_to_db：20*log10(|x|+eps)，再按最后维峰值下压 top_db。
torch::Tensor amp_to_db(const torch::Tensor& x) {
    auto x_db = 20.0 * (x.abs() + kAmplitudeEps).log10();
    auto max_result = x_db.max(-1);
    const torch::Tensor& max_values = std::get<0>(max_result);
    return torch::maximum(x_db, (max_values - kTopDb).unsqueeze(-1));
}

/// tools/torchgate/utils.py::temperature_sigmoid。
torch::Tensor temperature_sigmoid(const torch::Tensor& x, double x0, double temp_coeff) {
    return ((x - x0) / temp_coeff).sigmoid();
}

}  // namespace

// ============================================================================
// Impl
// ============================================================================

struct TorchGate::Impl {
    Impl(int sample_rate, Options opts);

    torch::Tensor generate_mask_smoothing_filter() const;
    torch::Tensor stationary_mask(const torch::Tensor& x_db,
                                  const std::optional<torch::Tensor>& xn) const;
    torch::Tensor nonstationary_mask(const torch::Tensor& x_abs) const;
    torch::Tensor forward(const torch::Tensor& x, const std::optional<torch::Tensor>& xn) const;

    /// 官方 torch.stft(..., return_complex=True, pad_mode="constant", center=True)。
    /// window 为 CPU float32；内部按 wave 的 device/dtype 搬运（相同 device 时不拷贝）。
    torch::Tensor stft(const torch::Tensor& wave) const {
        return wave.stft(options.n_fft, hop_length, win_length, stft_window.to(wave.device()),
                         /*center=*/true, /*pad_mode=*/"constant", /*normalized=*/false,
                         /*onesided=*/std::nullopt, /*return_complex=*/true);
    }

    models::dml::Gate directml;
    int sr = 16000;
    Options options;
    int64_t win_length = 0;
    int64_t hop_length = 0;
    torch::Tensor stft_window;       // CPU float32 [win_length]
    torch::Tensor smoothing_filter;  // CPU float32 [1,1,nf,nt]（未定义 = 不平滑）
};

TorchGate::Impl::Impl(int sample_rate, Options opts) : sr(sample_rate), options(std::move(opts)) {
    if (sr <= 0) {
        throw std::invalid_argument("TorchGate: sr 必须为正");
    }
    if (!(options.prop_decrease >= 0.0 && options.prop_decrease <= 1.0)) {
        throw std::invalid_argument("TorchGate: prop_decrease 必须在 [0, 1]（官方 assert）");
    }
    if (options.n_fft <= 0) {
        throw std::invalid_argument("TorchGate: n_fft 必须为正");
    }
    // 官方：win_length = n_fft if win_length is None else win_length
    win_length = options.win_length.value_or(options.n_fft);
    if (win_length <= 0 || win_length > options.n_fft) {
        throw std::invalid_argument("TorchGate: win_length 必须在 (0, n_fft]");
    }
    // 官方：hop_length = win_length // 4 if hop_length is None else hop_length
    hop_length = options.hop_length.value_or(win_length / 4);
    if (hop_length <= 0 || hop_length > win_length) {
        throw std::invalid_argument("TorchGate: hop_length 必须在 (0, win_length]");
    }
    if (options.n_movemean_nonstationary < 1) {
        throw std::invalid_argument("TorchGate: n_movemean_nonstationary 必须 >= 1");
    }
    if (!(options.temp_coeff_nonstationary > 0.0)) {
        throw std::invalid_argument("TorchGate: temp_coeff_nonstationary 必须 > 0");
    }
    // 官方 register_buffer("stft_window", torch.hann_window(win_length))
    stft_window = torch::hann_window(win_length, /*periodic=*/true,
                                     torch::TensorOptions().dtype(torch::kFloat32));
    smoothing_filter = generate_mask_smoothing_filter();
}

/// 官方 _generate_mask_smoothing_filter（torchgate.py:79-130）。
torch::Tensor TorchGate::Impl::generate_mask_smoothing_filter() const {
    if (!options.freq_mask_smooth_hz.has_value() && !options.time_mask_smooth_ms.has_value()) {
        return {};
    }
    // 官方：int(freq_mask_smooth_hz / (sr / (n_fft / 2)))，Python int() 向零截断。
    const double freq_bin_hz =
        static_cast<double>(sr) / (static_cast<double>(options.n_fft) / 2.0);
    int64_t n_grad_freq = 1;
    if (options.freq_mask_smooth_hz.has_value()) {
        n_grad_freq = static_cast<int64_t>(*options.freq_mask_smooth_hz / freq_bin_hz);
        if (n_grad_freq < 1) {
            throw std::invalid_argument("TorchGate: freq_mask_smooth_hz 太小（至少 " +
                                        std::to_string(static_cast<int64_t>(freq_bin_hz)) + " Hz）");
        }
    }
    // 官方：int(time_mask_smooth_ms / ((hop_length / sr) * 1000))
    const double hop_ms =
        (static_cast<double>(hop_length) / static_cast<double>(sr)) * 1000.0;
    int64_t n_grad_time = 1;
    if (options.time_mask_smooth_ms.has_value()) {
        n_grad_time = static_cast<int64_t>(*options.time_mask_smooth_ms / hop_ms);
        if (n_grad_time < 1) {
            throw std::invalid_argument("TorchGate: time_mask_smooth_ms 太小（至少 " +
                                        std::to_string(static_cast<int64_t>(hop_ms)) + " ms）");
        }
    }
    if (n_grad_time == 1 && n_grad_freq == 1) {
        return {};
    }
    // 官方：v_f/v_t = cat([linspace(0,1,n+1,endpoint=False), linspace(1,0,n+2)])[1:-1]
    auto v_f = torch::cat({linspace(0.0, 1.0, n_grad_freq + 1, /*endpoint=*/false),
                           linspace(1.0, 0.0, n_grad_freq + 2, /*endpoint=*/true)})
                   .slice(0, 1, -1);
    auto v_t = torch::cat({linspace(0.0, 1.0, n_grad_time + 1, /*endpoint=*/false),
                           linspace(1.0, 0.0, n_grad_time + 2, /*endpoint=*/true)})
                   .slice(0, 1, -1);
    // 官方：torch.outer(v_f, v_t).unsqueeze(0).unsqueeze(0)
    auto filter = (v_f.unsqueeze(1) * v_t.unsqueeze(0)).unsqueeze(0).unsqueeze(0);
    return filter / filter.sum();
}

/// 官方 _stationary_mask（torchgate.py:132-180）。
torch::Tensor TorchGate::Impl::stationary_mask(const torch::Tensor& x_db,
                                               const std::optional<torch::Tensor>& xn) const {
    torch::Tensor xn_db;
    if (xn.has_value()) {
        if (xn->dim() != 2 || x_db.dim() != 3) {
            throw std::invalid_argument("TorchGate: x 必须是 [B, N]，xn 必须是 [B, M]");
        }
        if (xn->size(0) != x_db.size(0)) {
            throw std::invalid_argument("TorchGate: xn 的 batch 必须与 x 一致");
        }
        auto x_n = stft(*xn);
        xn_db = amp_to_db(x_n).to(x_db.dtype());
    } else {
        xn_db = x_db;
    }
    // 官方：std_freq_noise, mean_freq_noise = torch.std_mean(XN_db, dim=-1)
    auto std_mean = at::std_mean(xn_db, at::IntArrayRef{-1}, /*unbiased=*/true);
    const torch::Tensor& std_freq_noise = std::get<0>(std_mean);
    const torch::Tensor& mean_freq_noise = std::get<1>(std_mean);
    auto noise_thresh = mean_freq_noise + std_freq_noise * options.n_std_thresh_stationary;
    // 官方：sig_mask = X_db > noise_thresh.unsqueeze(2)（X_db 为 [B, freq, frames]）
    return (x_db > noise_thresh.unsqueeze(-1));
}

/// 官方 _nonstationary_mask（torchgate.py:182-213）。
torch::Tensor TorchGate::Impl::nonstationary_mask(const torch::Tensor& x_abs) const {
    const int64_t frames = x_abs.size(-1);
    // 官方：conv1d(X_abs.reshape(-1,1,frames), ones(n_movemean), padding="same") / n_movemean
    auto kernel = torch::ones({options.n_movemean_nonstationary}, x_abs.options()).view({1, 1, -1});
    auto x_smoothed = torch::nn::functional::conv1d(
                          x_abs.reshape({-1, 1, frames}), kernel,
                          torch::nn::functional::Conv1dFuncOptions().padding(torch::kSame))
                          .view(x_abs.sizes()) /
                      static_cast<double>(options.n_movemean_nonstationary);
    // 官方：slowness_ratio = (X_abs - X_smoothed) / (X_smoothed + 1e-6)
    auto slowness_ratio = (x_abs - x_smoothed) / (x_smoothed + 1e-6);
    return temperature_sigmoid(slowness_ratio, options.n_thresh_nonstationary,
                               options.temp_coeff_nonstationary);
}

/// 官方 forward（torchgate.py:215-285）。
torch::Tensor TorchGate::Impl::forward(const torch::Tensor& x,
                                       const std::optional<torch::Tensor>& xn) const {
    if (x.dim() != 2) {
        throw std::invalid_argument("TorchGate: x 必须是 [B, N]");
    }
    torch::NoGradGuard no_grad;
    const bool upcast = x.scalar_type() == torch::kFloat16;
    // 实时路径输入本身是 float32；half 输入统一升 float32 计算再降回（官方模型在
    // 实时 GUI 里也只处理 float32 缓冲；CUDA 的 istft 需要 float32 复数谱）。
    auto input = upcast ? x.to(torch::kFloat32) : x;
    auto window = stft_window.to(input.device());
    // 官方 torch.stft(x, n_fft, hop, win, return_complex=True, pad_mode="constant", center=True)
    auto spectrum = input.stft(options.n_fft, hop_length, win_length, window, /*center=*/true,
                               /*pad_mode=*/"constant", /*normalized=*/false,
                               /*onesided=*/std::nullopt, /*return_complex=*/true);
    torch::Tensor sig_mask;
    if (options.nonstationary) {
        // 官方：sig_mask = self._nonstationary_mask(X.abs())
        sig_mask = nonstationary_mask(spectrum.abs());
    } else {
        // 官方：sig_mask = self._stationary_mask(amp_to_db(X), xn)
        std::optional<torch::Tensor> xn_device = xn;
        if (xn_device.has_value() && xn_device->device() != input.device()) {
            xn_device = xn_device->to(input.device());
        }
        if (xn_device.has_value() && xn_device->scalar_type() == torch::kFloat16) {
            xn_device = xn_device->to(torch::kFloat32);
        }
        sig_mask = stationary_mask(amp_to_db(spectrum), xn_device);
    }
    // 官方：sig_mask = prop_decrease * (sig_mask.float() - 1.0) + 1.0
    sig_mask = options.prop_decrease * (sig_mask.to(torch::kFloat32) - 1.0) + 1.0;
    // 官方：conv2d(sig_mask.unsqueeze(1), smoothing_filter.to(sig_mask.dtype), padding="same")
    if (smoothing_filter.defined()) {
        sig_mask = torch::nn::functional::conv2d(
            sig_mask.unsqueeze(1),
            smoothing_filter.to(sig_mask.device()).to(sig_mask.dtype()),
            torch::nn::functional::Conv2dFuncOptions().padding(torch::kSame));
    }
    // 官方：Y = X * sig_mask.squeeze(1)
    auto y = spectrum * sig_mask.squeeze(1);
    // 官方：torch.istft(Y, n_fft, hop, win, center=True, window=stft_window)
    auto out = y.istft(options.n_fft, hop_length, win_length, window,
                       /*center=*/true, /*normalized=*/false, /*onesided=*/std::nullopt,
                       /*length=*/std::nullopt, /*return_complex=*/false);
    // 官方：return y.to(dtype=x.dtype)
    return upcast ? out.to(x.dtype()) : out;
}

// ============================================================================
// TorchGate 转发
// ============================================================================

TorchGate::TorchGate(int sample_rate, Options options)
    : impl_(std::make_unique<Impl>(sample_rate, std::move(options))) {}

TorchGate::~TorchGate() = default;

void TorchGate::enable_directml(models::dml::DmlBackend& backend) {
    impl_->directml = models::dml::open_gate(backend, impl_->options, impl_->hop_length,
                                             impl_->stft_window, impl_->smoothing_filter);
}

TorchGate::TorchGate(TorchGate&&) noexcept = default;
TorchGate& TorchGate::operator=(TorchGate&&) noexcept = default;

torch::Tensor TorchGate::forward(const torch::Tensor& x,
                                 const std::optional<torch::Tensor>& xn) const {
    if (impl_->directml) return impl_->directml(x, xn);
    return impl_->forward(x, xn);
}

int TorchGate::sample_rate() const { return impl_->sr; }
int64_t TorchGate::n_fft() const { return impl_->options.n_fft; }
int64_t TorchGate::win_length() const { return impl_->win_length; }
int64_t TorchGate::hop_length() const { return impl_->hop_length; }
double TorchGate::prop_decrease() const { return impl_->options.prop_decrease; }
bool TorchGate::nonstationary() const { return impl_->options.nonstationary; }
torch::Tensor TorchGate::smoothing_filter() const { return impl_->smoothing_filter; }

}  // namespace rvc::core
