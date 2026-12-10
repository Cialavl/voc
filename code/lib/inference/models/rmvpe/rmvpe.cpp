// RMVPE 音高提取（对应 infer/rmvpe.py 的 RMVPE / MelSpectrogram / E2E / decode）。
//
// 推理链路：
//   audio [1, N] @16 kHz
//     → torch.stft(1024 / 160 / 1024, hann, center=True, reflect 填充)
//     → sqrt(real^2 + imag^2) → librosa htk mel(128, fmin=30, fmax=8000) → log(clamp 1e-5)
//   mel [1, 128, T]
//     → 帧数右补 0 到 32 的倍数 → E2E（DeepUnet + cnn + BiGRU + Linear + Sigmoid）
//     → salience [1, T, 360]
//   decode：cents_mapping = 20*arange(360) + 1997.3794084376191（两侧 pad 4），
//           每帧 argmax 后取 9 格加权平均，max <= threshold 置 0，
//           f0 = 10 * 2^(cents/1200)，f0 == 10 → 0。
//
// 注意：RMVPE.__init__ 实际传参是 MelSpectrogram(is_half, 128, 16000, 1024, 160, None, 30, 8000)，
// 即 mel_fmin = 30（不是 0）、mel_fmax = 8000、clamp = 1e-5；这里按实际参考实现对齐。
//
// 数值精度说明（为什么 mel 前端内部用 float64）：
//   参考张量由 torch 2.4.1 的 float32 路径生成；本工程 LibTorch 2.15 的 float32 FFT 是另一份
//   独立的舍入实现，两边的 1 ulp 级差异会在低能量 mel bin 上被 log 放大：实测 log-mel
//   max_abs ~1.1e-4（超过 1e-4 容差）。前端改在内部用 float64 计算（窗函数、mel 基的取值
//   仍先按 Python 的 float32 结果取整），等价于消除本实现自身舍入，与参考的差降到 ~5.6e-5；
//   输出仍为 float32，hidden/f0 精度不受影响（hidden max_abs ~1e-6）。
//
// 设备/精度支持（M2 GPU 前置 + M3 原生 fp16）：
//   - load 后默认 CPU + float32；to(device) 等价于 to(device, kFloat32)。
//   - to(device, dtype) 迁移全部权重 + 内部 buffer，并把权重统一转成 dtype；
//     仅允许 kFloat32 / kFloat16，float16 仅允许 CUDA 设备（CPU 上 half 的卷积/GRU
//     推理路径不可用，直接抛异常说明原因）。
//   - extract_mel / hidden 接受任意设备/浮点 dtype 的输入（内部统一 .to(device_) / .to(dtype_)），
//     返回值在 device_/dtype_ 上；推理路径内不做 CPU 中转。
//   - mel 前端内部固定用 float64 计算（精度需要，见上），输入从 dtype upcast，输出再 cast 回 dtype；
//     decode 返回 vector<float>，属于允许的“解码中转”，其内部把 salience 取到 CPU + float64 累加。

#include "rvc/models/rmvpe.hpp"

#include "lib/inference/models/rmvpe/detail/rmvpe/e2e_model.hpp"

#include <torch/torch.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rvc::models {
namespace {

// MelSpectrogram：RMVPE(mel_extractor) 的固定参数。
constexpr int64_t kSampleRate = 16000;
constexpr int64_t kNfft = 1024;
constexpr int64_t kHopLength = 160;
constexpr int64_t kWinLength = 1024;
constexpr int64_t kNMels = 128;
constexpr int64_t kNFreqBins = kNfft / 2 + 1;  // 513
constexpr double kMelFmin = 30.0;              // 见文件头注释：Python 侧是 30 不是 0
constexpr double kMelFmax = 8000.0;
constexpr double kLogClamp = 1e-5;

// decode / mel2hidden 参数。
constexpr int64_t kNCents = 360;
constexpr int64_t kCentsPad = 4;  // np.pad(cents_mapping, (4, 4))
constexpr double kCentsOffset = 1997.3794084376191;
constexpr int64_t kFrameAlign = 32;                  // mel2hidden 把帧数补到 32 的倍数
constexpr int64_t kWindowWidth = 2 * kCentsPad + 1;  // 9 格局部平均

/// 把帧数向上取整到 align 的倍数（Python: 32 * ((n_frames - 1) // 32 + 1)）。
int64_t align_frames(int64_t frames, int64_t align) {
    return ((frames + align - 1) / align) * align;
}

/// 取出 state_dict 张量。
///
/// io::load_checkpoint 面向 RVC 的 .pth（顶层 dict 里 weight 是嵌套 state_dict）；
/// rmvpe.pt 是纯 torch.save(OrderedDict)，741 个张量直接就是顶层键，被 io 层收进
/// Checkpoint::metadata（Value 的 Tensor 分支）。这里两种布局都兼容。
std::unordered_map<std::string, torch::Tensor> collect_state_dict(const io::Checkpoint& checkpoint) {
    std::unordered_map<std::string, torch::Tensor> state;
    state.reserve(checkpoint.weight.size() + checkpoint.metadata.size());
    for (const auto& [name, tensor] : checkpoint.weight) {
        state.emplace(name, tensor);
    }
    for (const auto& [name, value] : checkpoint.metadata) {
        if (value.is_tensor()) {
            state.emplace(name, value.as_tensor());
        }
    }
    return state;
}

/// 复刻 librosa.filters.mel(sr=16000, n_fft=1024, n_mels=128, fmin=30, fmax=8000, htk=True)
/// 的 htk + slaney 归一化 mel 基 [128, 513]（float32）。
///
/// 与 librosa 0.10.2 / numpy 1.26 的运算顺序一致：中间量用 float64 计算，三角权重先
/// 写进 float32 数组，再乘 slaney 面积归一化系数（float64 乘完 cast 回 float32）。
torch::Tensor build_mel_basis() {
    constexpr int64_t kMelFrequencies = kNMels + 2;  // n_mels + 2 个三角中心频率
    std::array<double, static_cast<size_t>(kMelFrequencies)> mel_freq{};
    const double min_mel = 2595.0 * std::log10(1.0 + kMelFmin / 700.0);
    const double max_mel = 2595.0 * std::log10(1.0 + kMelFmax / 700.0);
    const double mel_step = (max_mel - min_mel) / static_cast<double>(kMelFrequencies - 1);
    for (int64_t i = 0; i < kMelFrequencies; ++i) {
        const double mel = min_mel + static_cast<double>(i) * mel_step;
        mel_freq[static_cast<size_t>(i)] = 700.0 * (std::pow(10.0, mel / 2595.0) - 1.0);
    }
    // np.linspace 的末端强制取 stop。
    mel_freq[static_cast<size_t>(kMelFrequencies - 1)] = 700.0 * (std::pow(10.0, max_mel / 2595.0) - 1.0);

    // np.fft.rfftfreq(1024, 1 / 16000)：k * (1 / (1024 * (1 / 16000)))，float64。
    std::array<double, static_cast<size_t>(kNFreqBins)> fft_freq{};
    const double sample_period = 1.0 / static_cast<double>(kSampleRate);
    const double bin_width = 1.0 / (static_cast<double>(kNfft) * sample_period);
    for (int64_t k = 0; k < kNFreqBins; ++k) {
        fft_freq[static_cast<size_t>(k)] = static_cast<double>(k) * bin_width;
    }

    torch::Tensor basis = torch::empty({kNMels, kNFreqBins}, torch::TensorOptions().dtype(torch::kFloat32));
    float* out = basis.data_ptr<float>();
    for (int64_t i = 0; i < kNMels; ++i) {
        const size_t lower_index = static_cast<size_t>(i);
        const double lower_diff = mel_freq[lower_index + 1] - mel_freq[lower_index];
        const double upper_diff = mel_freq[lower_index + 2] - mel_freq[lower_index + 1];
        const double enorm = 2.0 / (mel_freq[lower_index + 2] - mel_freq[lower_index]);
        for (int64_t k = 0; k < kNFreqBins; ++k) {
            const double freq = fft_freq[static_cast<size_t>(k)];
            const double lower = -(mel_freq[lower_index] - freq) / lower_diff;
            const double upper = (mel_freq[lower_index + 2] - freq) / upper_diff;
            const auto weight = static_cast<float>(std::max(0.0, std::min(lower, upper)));
            out[i * kNFreqBins + k] = static_cast<float>(static_cast<double>(weight) * enorm);
        }
    }
    return basis;
}

}  // namespace

struct Rmvpe::Impl {
    detail::E2eModel model;
    /// [128, 513] float64：数值先按 Python 的 float32 mel 基取整，再做 double 矩阵乘。
    torch::Tensor mel_basis;
    /// [1024] float32（periodic hann，与 torch.hann_window(1024) 一致；STFT 前转 float64）。
    torch::Tensor hann_window;
    /// cents_mapping = 20*arange(360) + 1997.3794084376191，两侧各 pad 4 个 0 → 368 项
    /// （纯主机端常数，解码时使用，不随设备迁移）。
    std::array<double, static_cast<size_t>(kNCents + 2 * kCentsPad)> cents_mapping{};

    /// 当前设备；load 后默认 CPU。
    torch::Device device_ = torch::kCPU;
    /// 当前权重 dtype；load 后默认 float32。
    torch::ScalarType dtype_ = torch::kFloat32;

    /// 把 E2E 权重迁移并转成 dtype；mel 基/hann 窗只需跟随设备（前端内部固定 float64/float32）。
    void to(const torch::Device& device, torch::ScalarType dtype);

    /// Python: MelSpectrogram.forward(audio, center=True)
    torch::Tensor extract_mel(const torch::Tensor& audio) const;
    /// Python: RMVPE.mel2hidden(mel)（补零到 32 的倍数 → E2E → 截回原帧数）
    torch::Tensor hidden(const torch::Tensor& mel) const;
};

void Rmvpe::Impl::to(const torch::Device& device, torch::ScalarType dtype) {
    TORCH_CHECK(dtype == torch::kFloat32 || dtype == torch::kFloat16,
                "Rmvpe 只支持 float32 / float16 权重，收到 ", dtype);
    TORCH_CHECK(dtype == torch::kFloat32 || device.is_cuda(),
                "Rmvpe 的 float16 只支持 CUDA 设备：CPU 上没有 half 的卷积/GRU 推理路径，收到设备 ",
                device);
    torch::NoGradGuard no_grad;
    model.to(device, dtype);
    // mel 前端固定内部 float64（mel 基 float64、hann 窗保留 Python 的 float32 取值），
    // 它们只跟随设备，不随 dtype 转换；extract_mel 的输入/输出在边界上做 upcast/cast。
    mel_basis = mel_basis.to(device);
    hann_window = hann_window.to(device);
    TORCH_CHECK(mel_basis.device().type() == device.type() && hann_window.device().type() == device.type(),
                "RMVPE 内部 buffer 迁移到设备失败：期望 ", device, "，实际 ", mel_basis.device(), "/",
                hann_window.device());
    // 归一化 device_：torch::kCUDA 这类不带 index 的请求会落到“当前 CUDA 设备”，
    // 这里记录实际落地的设备（cpu / cuda:0 …），后续 .to(device_) 不再有歧义。
    device_ = mel_basis.device();
    dtype_ = dtype;
}

torch::Tensor Rmvpe::Impl::extract_mel(const torch::Tensor& audio) const {
    torch::NoGradGuard no_grad;
    // 输入可能来自任意设备/浮点 dtype：统一搬到当前设备，并在内部 upcast 到 float64。
    // （half/float32 → float64 都是精确转换，所以这里的输入 dtype 不影响数值）
    torch::Tensor input = audio.detach().to(device_).to(torch::kFloat64);
    if (input.dim() == 1) {
        input = input.unsqueeze(0);
    }
    TORCH_CHECK(input.dim() == 2 && input.size(0) >= 1,
                "Rmvpe::extract_mel 需要 [N] 或 [B, N] 的音频，实际维度 ", input.dim());
    // 前端特征在内部用 float64 计算（任务允许：float64 内部计算保留，边界 cast）：
    //   参考链路的 STFT 是 torch 2.4.1 的 float32 FFT；本工程 LibTorch 2.15 的 float32 FFT
    //   只是“另一个”舍入实现，两者在低能量 mel bin 上的差异经 log 放大到 ~1.1e-4（超容差）。
    //   改用 float64 计算等价于消除本实现自身的舍入，与 Python 参考的差降到 ~5.6e-5；
    //   窗函数仍先按 Python 的 float32 hann_window 取值再转 double，mel 基同样先按 float32 取整。
    // center=True 时 torch.stft 默认 reflect 填充 n_fft/2；win_length == n_fft 时窗不居中填充。
    const torch::Tensor spectrum = torch::stft(
        input, kNfft, /*hop_length=*/kHopLength, /*win_length=*/kWinLength,
        hann_window.to(torch::kFloat64), /*center=*/true, /*pad_mode=*/"reflect", /*normalized=*/false,
        /*onesided=*/true, /*return_complex=*/true);
    const torch::Tensor magnitude =
        torch::sqrt(torch::real(spectrum).pow(2) + torch::imag(spectrum).pow(2));
    const torch::Tensor mel = torch::matmul(mel_basis, magnitude);
    // 输出 cast 回当前 dtype（fp16 模型上 mel 也是 fp16），并留在当前设备。
    return torch::log(mel.clamp_min(kLogClamp)).to(dtype_);
}

torch::Tensor Rmvpe::Impl::hidden(const torch::Tensor& mel) const {
    torch::NoGradGuard no_grad;
    // 输入可能来自任意设备/浮点 dtype：统一搬到当前设备并转成当前 dtype；
    // 返回值（slice）也在 device_/dtype_ 上。E2E 全程按 dtype 计算（half 时由 ATen/cuDNN
    // 内部以 float32 累加），不做额外的 upcast。
    torch::Tensor input = mel.detach().to(device_).to(dtype_);
    TORCH_CHECK(input.dim() == 3 && input.size(0) == 1 && input.size(1) == kNMels,
                "Rmvpe::hidden 需要 [1, 128, T] 的 mel");
    const int64_t frames = input.size(2);
    const int64_t aligned = align_frames(frames, kFrameAlign);
    if (aligned > frames) {
        input = torch::constant_pad_nd(input, {0, aligned - frames}, 0.0);
    }
    const torch::Tensor salience = model.forward(input);
    TORCH_CHECK(salience.dim() == 3 && salience.size(0) == 1 && salience.size(2) == kNCents,
                "Rmvpe::hidden 的 E2E 输出形状异常");
    return salience.slice(/*dim=*/1, /*start=*/0, /*end=*/frames);
}

std::expected<std::unique_ptr<Rmvpe>, std::string> Rmvpe::load(const io::Checkpoint& weights) {
    auto state_dict = collect_state_dict(weights);
    if (state_dict.empty()) {
        return std::unexpected("RMVPE 检查点里没有任何张量（期望 rmvpe.pt 的 741 个 state_dict 张量）");
    }
    auto model = detail::E2eModel::load(state_dict);
    if (!model) {
        return std::unexpected(model.error());
    }
    std::unique_ptr<Impl> impl{new Impl()};
    impl->model = std::move(*model);
    // Python 的 mel 基是 float32（librosa 计算后 cast）；这里保持同样的 float32 取整，
    // 再转 float64 参与 STFT 之后的矩阵乘。
    impl->mel_basis = build_mel_basis().to(torch::kFloat64);
    impl->hann_window = torch::hann_window(kWinLength);
    // load 后默认 CPU + float32：显式走一遍迁移（同一设备/精度时 .to 不复制，仅统一 + 校验），
    // 保证权重/buffer 与 device_/dtype_ 一致。
    impl->to(torch::kCPU, torch::kFloat32);
    for (int64_t i = 0; i < static_cast<int64_t>(impl->cents_mapping.size()); ++i) {
        const int64_t cents_index = i - kCentsPad;
        impl->cents_mapping[static_cast<size_t>(i)] =
            (cents_index >= 0 && cents_index < kNCents)
                ? 20.0 * static_cast<double>(cents_index) + kCentsOffset
                : 0.0;
    }
    return std::unique_ptr<Rmvpe>{new Rmvpe(std::move(impl))};
}

torch::Tensor Rmvpe::extract_mel(const torch::Tensor& audio) const {
    return impl_->extract_mel(audio);
}

torch::Tensor Rmvpe::hidden(const torch::Tensor& mel) const {
    return impl_->hidden(mel);
}

void Rmvpe::to(torch::Device device) {
    impl_->to(device, torch::kFloat32);
}

void Rmvpe::to(torch::Device device, torch::ScalarType dtype) {
    impl_->to(device, dtype);
}

torch::Device Rmvpe::device() const {
    return impl_->device_;
}

torch::ScalarType Rmvpe::dtype() const {
    return impl_->dtype_;
}

std::vector<float> Rmvpe::decode(const torch::Tensor& hidden, float threshold) const {
    torch::NoGradGuard no_grad;
    // salience 可能来自任意设备/dtype（fp16 模型上也是 fp16）：解码统一取到 CPU 并转 float32，
    // 之后的 cents 加权在 double 上累加（属于任务允许的“解码中转”与精度敏感归约）。
    torch::Tensor salience = hidden.detach().to(torch::kCPU).to(torch::kFloat32);
    if (salience.dim() == 3) {
        TORCH_CHECK(salience.size(0) == 1, "Rmvpe::decode 只支持 batch=1 的 salience");
        salience = salience.squeeze(0);
    }
    TORCH_CHECK(salience.dim() == 2, "Rmvpe::decode 需要 [T, 360] 或 [1, T, 360] 的 salience");
    TORCH_CHECK(salience.size(1) == kNCents, "Rmvpe::decode 需要 salience 的最后一维为 ", kNCents);
    salience = salience.contiguous();

    const int64_t frames = salience.size(0);
    const float* data = salience.data_ptr<float>();
    const double thred = static_cast<double>(threshold);

    std::vector<float> f0(static_cast<size_t>(frames), 0.0F);
    for (int64_t frame = 0; frame < frames; ++frame) {
        const float* row = data + frame * kNCents;
        // np.argmax：取第一个最大值。
        int64_t center = 0;
        float maximum = row[0];
        for (int64_t index = 1; index < kNCents; ++index) {
            if (row[index] > maximum) {
                maximum = row[index];
                center = index;
            }
        }
        // salience 两侧 pad 4 个 0 后取 [center, center + 9) 窗口；
        // cents_mapping 同步 pad 4 个 0，窗口下标同为 center + j。
        double product_sum = 0.0;
        double weight_sum = 0.0;
        for (int64_t j = 0; j < kWindowWidth; ++j) {
            const int64_t cents_index = center + j;
            const int64_t salience_index = cents_index - kCentsPad;
            const double value = (salience_index >= 0 && salience_index < kNCents)
                                     ? static_cast<double>(row[salience_index])
                                     : 0.0;
            product_sum += value * impl_->cents_mapping[static_cast<size_t>(cents_index)];
            weight_sum += value;
        }
        // numpy 会算出 0/0=nan，但随后 mask（maxx <= thred）把该帧清零，这里直接给 0。
        double cents = weight_sum > 0.0 ? product_sum / weight_sum : 0.0;
        // 原始 Python：maxx = np.max(padded_salience)，补的 0 不影响最大值（sigmoid >= 0）。
        const double maxx = std::max(static_cast<double>(maximum), 0.0);
        if (maxx <= thred) {
            cents = 0.0;
        }
        double value = 10.0 * std::pow(2.0, cents / 1200.0);
        if (value == 10.0) {
            value = 0.0;  // Python: f0[f0 == 10] = 0
        }
        f0[static_cast<size_t>(frame)] = static_cast<float>(value);
    }
    return f0;
}

std::vector<float> Rmvpe::infer_from_audio(const torch::Tensor& audio, float threshold) const {
    const torch::Tensor mel = extract_mel(audio);
    const torch::Tensor salience = hidden(mel);
    return decode(salience, threshold);
}

Rmvpe::Rmvpe(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

Rmvpe::~Rmvpe() = default;

Rmvpe::Rmvpe(Rmvpe&&) noexcept = default;

Rmvpe& Rmvpe::operator=(Rmvpe&&) noexcept = default;

}  // namespace rvc::models
