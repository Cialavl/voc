module;
#include <torch/torch.h>
#include <torch/types.h>

#include <cmath>

module rvc.models.detail.netg;
import std;

extern "C++" {
namespace rvc::models::detail::netg {
namespace {

constexpr double kLreluSlope = 0.1;          // modules.LRELU_SLOPE
constexpr double kFinalLreluSlope = 0.01;    // F.leaky_relu(x) 默认 negative_slope
constexpr float kSineAmp = 0.1f;
constexpr float kNoiseStd = 0.003f;
constexpr int64_t kVoicedThreshold = 0;

/// modules.py::ResBlock1.forward（x_mask 恒为 None）
torch::Tensor resblock1_forward(const ResBlock1Params& params, torch::Tensor x) {
    for (size_t index = 0; index < params.convs1.size(); ++index) {
        auto xt = torch::leaky_relu(x, kLreluSlope);
        xt = conv1d_forward(xt, params.convs1[index]);
        xt = torch::leaky_relu(xt, kLreluSlope);
        xt = conv1d_forward(xt, params.convs2[index]);
        x = xt + x;
    }
    return x;
}

/// infer/module/models.py::SineGen._f02uv
torch::Tensor f02uv(const torch::Tensor& f0) {
    auto uv = torch::ones_like(f0);
    return uv * (f0 > kVoicedThreshold).to(f0.dtype());
}

/// infer/module/models.py::SineGen._f02sine（harmonic_num=0 → dim=1，rand_ini 恒为 0）
torch::Tensor f02sine(const torch::Tensor& f0, int64_t upp, int64_t sampling_rate) {
    const int64_t batch = f0.size(0);
    const int64_t frames = f0.size(1);
    // rad = f0 / sampling_rate * arange(1, upp + 1)
    const auto phase = torch::arange(1, upp + 1, f0.options());
    auto rad = f0 / static_cast<double>(sampling_rate) * phase;
    auto rad2 = torch::fmod(rad.slice(2, upp - 1, upp) + 0.5, 1.0) - 0.5;
    auto rad_acc = torch::fmod(rad2.cumsum(1), 1.0).to(f0.dtype());
    // F.pad(rad_acc, (0, 0, 1, -1))：帧维右移一位、前面补 0
    auto shifted = torch::cat(
        {torch::zeros({batch, 1, 1}, f0.options()), rad_acc.slice(1, 0, frames - 1)}, 1);
    rad = rad + shifted;
    rad = rad.reshape({batch, -1, 1});
    const int64_t harmonic_num = 0;
    const int64_t dim = harmonic_num + 1;
    const auto harmonic = torch::arange(1, dim + 1, f0.options()).reshape({1, 1, dim});
    rad = rad * harmonic;
    // rand_ini = torch.rand(1, 1, self.dim); rand_ini[..., 0] = 0
    // harmonic_num == 0 时 dim == 1，rand_ini 全 0，对结果无影响（Python 侧同样丢弃随机数）。
    constexpr float kTwoPi = 6.283185307179586f;  // 2 * np.pi，转 float32 后与 Python 标量一致
    return torch::sin(rad * kTwoPi);
}

/// infer/module/models.py::SineGen.forward
///
/// dtype：Python 的 SineGen 始终在 float32 里合成谐波（即使 net_g 是 half，
/// sine_waves 也是 fp32，直到进 l_linear 之前才 cast 成权重 dtype）。相位累积
/// （fmod/cumsum）对 f0 的量化非常敏感，所以这里统一 upcast 到 float32 计算，
/// 调用方再把结果 cast 回模型 dtype；谐波源噪声也按 fp32 参与运算。
torch::Tensor sine_gen(const torch::Tensor& f0_input,
                       int64_t upp,
                       int64_t sampling_rate,
                       const torch::Tensor& source_noise) {
    auto f0 = f0_input.to(torch::kFloat32).unsqueeze(1).transpose(1, 2);  // [b, T, 1]
    auto sine_waves = f02sine(f0, upp, sampling_rate) * kSineAmp;

    auto uv = f02uv(f0);
    uv = upsample_nearest(uv.transpose(2, 1), upp).transpose(2, 1);

    const auto noise_amp = uv * kNoiseStd + (torch::ones_like(uv) - uv) * kSineAmp / 3.0f;
    torch::Tensor randn;
    if (source_noise.defined()) {
        if (source_noise.sizes() != sine_waves.sizes()) {
            fail("SineGen source_noise shape mismatch");
        }
        randn = source_noise.to(torch::kFloat32);
    } else {
        // 与 Python 一致：randn_like(sine_waves)，而 sine_waves 是 fp32 → 噪声也是 fp32。
        randn = torch::randn_like(sine_waves);
    }
    const auto noise = noise_amp * randn;
    return sine_waves * uv + noise;
}

}  // namespace

Generator Generator::load(const WeightMap& weights, const SynthesizerConfig& config) {
    Generator generator;
    generator.nsf_ = config.if_f0 != 0;
    generator.num_kernels_ = static_cast<int64_t>(config.resblock_kernel_sizes.size());
    generator.num_upsamples_ = static_cast<int64_t>(config.upsample_rates.size());
    generator.sampling_rate_ = config.sr;
    generator.upp_ = 1;
    for (const auto rate : config.upsample_rates) {
        generator.upp_ *= rate;
    }
    if (config.resblock != "1") {
        fail("only ResBlock1 is supported (config.resblock != \"1\")");
    }
    if (config.upsample_rates.size() != config.upsample_kernel_sizes.size()) {
        fail("upsample_rates / upsample_kernel_sizes size mismatch");
    }

    generator.conv_pre_ = make_conv1d(weights, "dec.conv_pre", 3);
    if (has(weights, "dec.cond.weight")) {
        generator.cond_ = make_conv1d(weights, "dec.cond", 0);
    }

    generator.ups_.reserve(config.upsample_rates.size());
    for (size_t index = 0; index < config.upsample_rates.size(); ++index) {
        const int64_t stride = config.upsample_rates[index];
        const int64_t kernel = config.upsample_kernel_sizes[index];
        const int64_t padding = (kernel - stride) / 2;
        generator.ups_.push_back(make_conv_transpose1d(
            weights, "dec.ups." + std::to_string(index), padding, stride));
    }

    if (generator.nsf_) {
        generator.noise_convs_.reserve(generator.num_upsamples_);
        for (int64_t index = 0; index < generator.num_upsamples_; ++index) {
            int64_t stride_f0 = 1;
            for (int64_t next = index + 1; next < generator.num_upsamples_; ++next) {
                stride_f0 *= config.upsample_rates[static_cast<size_t>(next)];
            }
            int64_t kernel = 1;
            int64_t stride = 1;
            int64_t padding = 0;
            if (index + 1 < generator.num_upsamples_) {
                kernel = stride_f0 * 2;
                stride = stride_f0;
                padding = stride_f0 / 2;
            }
            auto conv = make_conv1d(weights, "dec.noise_convs." + std::to_string(index), padding, stride);
            if (conv.kernel_size() != kernel) {
                fail("noise_convs kernel size mismatch");
            }
            generator.noise_convs_.push_back(std::move(conv));
        }
    }

    generator.resblocks_.reserve(
        static_cast<size_t>(generator.num_upsamples_ * generator.num_kernels_));
    for (int64_t i = 0; i < generator.num_upsamples_; ++i) {
        for (int64_t j = 0; j < generator.num_kernels_; ++j) {
            const std::string prefix = "dec.resblocks." +
                                       std::to_string(i * generator.num_kernels_ + j);
            const int64_t kernel = config.resblock_kernel_sizes[static_cast<size_t>(j)];
            if (config.resblock_dilation_sizes[static_cast<size_t>(j)].size() != 3) {
                fail("resblock_dilation_sizes must have 3 entries per kernel");
            }
            ResBlock1Params block;
            for (size_t m = 0; m < 3; ++m) {
                const int64_t dilation =
                    config.resblock_dilation_sizes[static_cast<size_t>(j)][m];
                const int64_t padding1 = (kernel * dilation - dilation) / 2;
                const int64_t padding2 = (kernel - 1) / 2;
                block.convs1[m] = make_conv1d(
                    weights, prefix + ".convs1." + std::to_string(m), padding1, 1, dilation);
                block.convs2[m] =
                    make_conv1d(weights, prefix + ".convs2." + std::to_string(m), padding2);
            }
            generator.resblocks_.push_back(std::move(block));
        }
    }

    generator.conv_post_ = make_conv1d(weights, "dec.conv_post", 3);
    if (generator.nsf_) {
        generator.l_linear_ = make_linear(weights, "dec.m_source.l_linear");
    }
    return generator;
}

void Generator::to(torch::Device device, torch::ScalarType dtype) {
    dtype_ = dtype;
    move_conv1d_to(conv_pre_, device, dtype);
    if (cond_.weight.defined()) {
        move_conv1d_to(cond_, device, dtype);
    }
    for (auto& up : ups_) {
        move_conv_transpose1d_to(up, device, dtype);
    }
    for (auto& conv : noise_convs_) {
        move_conv1d_to(conv, device, dtype);
    }
    for (auto& block : resblocks_) {
        for (auto& conv : block.convs1) {
            move_conv1d_to(conv, device, dtype);
        }
        for (auto& conv : block.convs2) {
            move_conv1d_to(conv, device, dtype);
        }
    }
    move_conv1d_to(conv_post_, device, dtype);
    if (l_linear_.weight.defined()) {
        move_linear_to(l_linear_, device, dtype);
    }
}

torch::Tensor Generator::forward(const torch::Tensor& x,
                                 const std::optional<torch::Tensor>& f0,
                                 const std::optional<torch::Tensor>& g,
                                 const torch::Tensor& source_noise,
                                 std::optional<int64_t> n_res, const dml::Decoder* decoder) const {
    torch::Tensor har_source;
    if (nsf_) {
        if (!f0.has_value()) {
            fail("nsf generator requires f0");
        }
        // SineGen 在 fp32 里合成，进 l_linear 前 cast 成模型 dtype（与 Python 一致）。
        auto sine_waves = sine_gen(*f0, upp_, sampling_rate_, source_noise);
        sine_waves = torch::tanh(linear_forward(sine_waves.to(dtype_), l_linear_));
        har_source = sine_waves.transpose(1, 2);  // [b, 1, T*upp]
    }

    torch::Tensor input = x;
    if (n_res.has_value()) {
        const int64_t n = *n_res;
        if (nsf_ && n * upp_ != har_source.size(2)) {
            har_source = interpolate_linear(har_source, n * upp_);
        }
        if (n != input.size(2)) {
            input = interpolate_linear(input, n);
        }
    }

    if (decoder) return (*decoder)(input, g.value_or(torch::Tensor{}), har_source);
    auto y = conv1d_forward(input, conv_pre_);
    if (g.has_value() && cond_.weight.defined()) {
        y = y + conv1d_forward(*g, cond_);
    }

    for (int64_t i = 0; i < num_upsamples_; ++i) {
        y = torch::leaky_relu(y, kLreluSlope);
        y = conv_transpose1d_forward(y, ups_[static_cast<size_t>(i)]);
        if (nsf_) {
            y = y + conv1d_forward(har_source, noise_convs_[static_cast<size_t>(i)]);
        }
        torch::Tensor xs;
        for (int64_t j = 0; j < num_kernels_; ++j) {
            const auto& block = resblocks_[static_cast<size_t>(i * num_kernels_ + j)];
            const auto current = resblock1_forward(block, y);
            if (!xs.defined()) {
                xs = current;
            } else {
                xs = xs + current;
            }
        }
        y = xs / num_kernels_;
    }

    y = torch::leaky_relu(y, kFinalLreluSlope);
    y = conv1d_forward(y, conv_post_);
    return torch::tanh(y);
}

}  // namespace rvc::models::detail::netg
} // extern "C++"
