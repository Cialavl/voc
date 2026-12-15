module;
#include <torch/torch.h>

#include <torch/nn/functional.h>
#include <torch/nn/init.h>

#include <cmath>
#include <cstdio>

module rvc.training.networks;
import std;
import rvc.train.api;

extern "C++" {
namespace rvc::train {
namespace {

constexpr double kLreluSlope = 0.1;
/// torch.nn.utils.spectral_norm 的默认参数（legacy 实现）。
constexpr int64_t kSpectralPowerIterations = 1;
constexpr double kSpectralEps = 1e-12;

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error("discriminators: " + message);
}

torch::TensorOptions float_options(torch::Device device) {
    return torch::TensorOptions().dtype(torch::kFloat32).device(device);
}

/// F.normalize(x, p=2, dim=0, eps=1e-12)：x / max(||x||_2, eps)。
torch::Tensor normalize_vector(const torch::Tensor& x) {
    auto norm = x.norm(2.0, /*dim=*/0, /*keepdim=*/false);
    return x / torch::clamp_min(norm, kSpectralEps);
}

/// norm_except_dim(v, 2, 0)：沿除 dim0 以外的所有维度求 L2 范数（keepdim）。
torch::Tensor norm_except_dim0(const torch::Tensor& v) {
    std::vector<int64_t> dims;
    dims.reserve(static_cast<std::size_t>(v.dim()));
    for (int64_t d = 1; d < v.dim(); ++d) {
        dims.push_back(d);
    }
    return v.norm(2.0, dims, /*keepdim=*/true);
}

/// legacy weight_norm（dim=0）折叠：w = v * (g / ||v||_2)。
torch::Tensor fold_weight_norm(const torch::Tensor& g, const torch::Tensor& v) {
    auto norm = norm_except_dim0(v);
    torch::Tensor g_broadcast = g;
    if (g.dim() != v.dim()) {
        std::vector<int64_t> shape(static_cast<std::size_t>(v.dim()), 1);
        shape[0] = g.numel();
        g_broadcast = g.reshape(shape);
    }
    return v * (g_broadcast / norm);
}

/// 一个带 weight_norm / spectral_norm 的卷积（Conv1d 或 Conv2d）。
///
/// 参数表示与 PyTorch legacy 实现一致：
///   weight_norm：weight_g / weight_v（weight_g 与 weight_v 同 rank、dim0 维为 1）
///   spectral_norm：weight_orig / weight_u / weight_v（u/v 是 buffer）
struct NormedConv {
    int64_t rank = 1;  ///< 1 = Conv1d，2 = Conv2d
    bool spectral = false;

    int64_t in_channels = 0;
    int64_t out_channels = 0;
    int64_t kernel = 0;                       ///< Conv1d
    int64_t kernel_h = 0, kernel_w = 0;       ///< Conv2d
    int64_t stride = 1;                       ///< Conv1d
    int64_t stride_h = 1, stride_w = 1;       ///< Conv2d
    int64_t padding = 0;                      ///< Conv1d
    int64_t pad_h = 0, pad_w = 0;             ///< Conv2d
    int64_t groups = 1;

    torch::Tensor bias;

    /// weight_norm
    torch::Tensor weight_g;
    torch::Tensor weight_v;
    /// spectral_norm
    torch::Tensor weight_orig;
    torch::Tensor u;
    torch::Tensor v;

    /// 由参数构造（随机初始化 + norm 参数化包装；语义等价 Python 的
    /// weight_norm(nn.ConvXd(...), "weight") / spectral_norm(nn.ConvXd(...), "weight")）。
    static NormedConv make(int64_t rank,
                           bool spectral,
                           int64_t in_channels,
                           int64_t out_channels,
                           int64_t kernel,
                           int64_t kernel_h,
                           int64_t kernel_w,
                           int64_t stride,
                           int64_t stride_h,
                           int64_t stride_w,
                           int64_t padding,
                           int64_t pad_h,
                           int64_t pad_w,
                           int64_t groups,
                           torch::Device device) {
        NormedConv conv;
        conv.rank = rank;
        conv.spectral = spectral;
        conv.in_channels = in_channels;
        conv.out_channels = out_channels;
        conv.kernel = kernel;
        conv.kernel_h = kernel_h;
        conv.kernel_w = kernel_w;
        conv.stride = stride;
        conv.stride_h = stride_h;
        conv.stride_w = stride_w;
        conv.padding = padding;
        conv.pad_h = pad_h;
        conv.pad_w = pad_w;
        conv.groups = groups;

        const auto options = float_options(device);
        // nn.ConvXd.reset_parameters()：weight ~ kaiming_uniform(a=sqrt(5))，bias ~ U(-1/sqrt(fan_in), 1/sqrt(fan_in))
        torch::Tensor weight;
        int64_t fan_in = 0;
        if (rank == 1) {
            weight = torch::empty({out_channels, in_channels / groups, kernel}, options);
            fan_in = (in_channels / groups) * kernel;
        } else {
            weight = torch::empty({out_channels, in_channels / groups, kernel_h, kernel_w}, options);
            fan_in = (in_channels / groups) * kernel_h * kernel_w;
        }
        torch::nn::init::kaiming_uniform_(weight, std::sqrt(5.0));
        auto bias = torch::empty({out_channels}, options);
        const double bound = fan_in > 0 ? 1.0 / std::sqrt(static_cast<double>(fan_in)) : 0.0;
        torch::nn::init::uniform_(bias, -bound, bound);

        if (spectral) {
            // spectral_norm apply：u = normalize(randn(h))，v = normalize(randn(w))，
            // h = out_channels，w = 其余维度乘积（dim=0 → reshape(out, -1)）。
            const int64_t height = weight.size(0);
            const int64_t width = weight.numel() / height;
            auto u = normalize_vector(torch::randn({height}, options));
            auto v = normalize_vector(torch::randn({width}, options));
            weight.set_requires_grad(true);
            bias.set_requires_grad(true);
            u.set_requires_grad(false);
            v.set_requires_grad(false);
            conv.weight_orig = weight;
            conv.u = u;
            conv.v = v;
        } else {
            // weight_norm apply：g = norm_except_dim(weight, 2, 0).data，v = weight.data。
            auto g = norm_except_dim0(weight).clone();
            weight.set_requires_grad(true);
            bias.set_requires_grad(true);
            g.set_requires_grad(true);
            conv.weight_g = g;
            conv.weight_v = weight;
        }
        conv.bias = bias;
        return conv;
    }

    /// 本次前向使用的等效权重。update=true 时先做 power iteration（训练模式；原地更新 u/v）。
    torch::Tensor effective_weight(bool update) {
        if (!spectral) {
            return fold_weight_norm(weight_g, weight_v);
        }
        auto weight_mat = weight_orig.reshape({out_channels, -1});
        if (update) {
            torch::NoGradGuard no_grad;
            for (int64_t iteration = 0; iteration < kSpectralPowerIterations; ++iteration) {
                auto v_new = normalize_vector(torch::mv(weight_mat.transpose(0, 1), u));
                v.copy_(v_new);
                auto u_new = normalize_vector(torch::mv(weight_mat, v));
                u.copy_(u_new);
            }
        }
        // 与 PyTorch 一致：power iteration 后 clone 再参与 sigma/除法，保证可安全跨 forward 反传。
        auto u_use = u.clone();
        auto v_use = v.clone();
        auto sigma = torch::dot(u_use, torch::mv(weight_mat, v_use));
        auto normalized = weight_mat / sigma;
        return normalized.reshape(weight_orig.sizes());
    }

    torch::Tensor forward(const torch::Tensor& input, bool update) {
        auto weight = effective_weight(update);
        if (rank == 1) {
            return torch::conv1d(input, weight, bias, {stride}, {padding}, {1}, groups);
        }
        return torch::conv2d(input, weight, bias, {stride_h, stride_w}, {pad_h, pad_w}, {1, 1},
                             groups);
    }

    void append_parameters(std::vector<torch::Tensor>& output) const {
        if (spectral) {
            output.push_back(weight_orig);
        } else {
            output.push_back(weight_g);
            output.push_back(weight_v);
        }
        if (bias.defined()) {
            output.push_back(bias);
        }
    }

    void write_state(const std::string& prefix,
                     std::unordered_map<std::string, torch::Tensor>& state) const {
        if (spectral) {
            state[prefix + ".weight_orig"] = weight_orig;
            state[prefix + ".weight_u"] = u;
            state[prefix + ".weight_v"] = v;
        } else {
            state[prefix + ".weight_g"] = weight_g;
            state[prefix + ".weight_v"] = weight_v;
        }
        if (bias.defined()) {
            state[prefix + ".bias"] = bias;
        }
    }

    void load_state(const std::string& prefix,
                    const std::unordered_map<std::string, torch::Tensor>& state,
                    bool strict,
                    std::set<std::string>& used) {
        // copy_ 到 requires_grad 的叶子参数属于 in-place 写，必须关掉 autograd。
        torch::NoGradGuard no_grad;
        auto assign = [&](torch::Tensor& destination, const std::string& key,
                          bool requires_grad) {
            const auto it = state.find(key);
            if (it == state.end()) {
                if (strict) {
                    fail("state_dict 缺少键：" + key);
                }
                return;
            }
            used.insert(key);
            const auto source = it->second;
            if (!source.defined()) {
                fail("state_dict 键未定义：" + key);
            }
            if (source.sizes() != destination.sizes()) {
                fail("state_dict 形状不匹配：" + key);
            }
            destination.copy_(source.detach().to(destination.device()).to(destination.dtype()));
            destination.set_requires_grad(requires_grad);
        };
        if (spectral) {
            assign(weight_orig, prefix + ".weight_orig", true);
            assign(u, prefix + ".weight_u", false);
            assign(v, prefix + ".weight_v", false);
        } else {
            assign(weight_g, prefix + ".weight_g", true);
            assign(weight_v, prefix + ".weight_v", true);
        }
        if (bias.defined()) {
            assign(bias, prefix + ".bias", true);
        }
    }
};

torch::Tensor leaky(torch::Tensor x) {
    return torch::leaky_relu(std::move(x), kLreluSlope);
}

using Fmap = std::vector<torch::Tensor>;

/// infer/module/models.py::DiscriminatorS（6 × Conv1d + conv_post）。
struct DiscriminatorS {
    std::vector<NormedConv> convs;
    NormedConv conv_post;

    static DiscriminatorS create(bool spectral, torch::Device device) {
        DiscriminatorS disc;
        auto add = [&](int64_t in_channels, int64_t out_channels, int64_t kernel, int64_t stride,
                       int64_t padding, int64_t groups) {
            disc.convs.push_back(NormedConv::make(/*rank=*/1, spectral, in_channels, out_channels,
                                                  kernel, 0, 0, stride, 1, 1, padding, 0, 0,
                                                  groups, device));
        };
        add(1, 16, 15, 1, 7, 1);
        add(16, 64, 41, 4, 20, 4);
        add(64, 256, 41, 4, 20, 16);
        add(256, 1024, 41, 4, 20, 64);
        add(1024, 1024, 41, 4, 20, 256);
        add(1024, 1024, 5, 1, 2, 1);
        disc.conv_post = NormedConv::make(/*rank=*/1, spectral, 1024, 1, 3, 0, 0, 1, 1, 1, 1, 0,
                                          0, 1, device);
        return disc;
    }

    std::pair<torch::Tensor, Fmap> forward(const torch::Tensor& input, bool update) {
        auto x = input;
        Fmap fmap;
        fmap.reserve(convs.size() + 1);
        for (auto& conv : convs) {
            x = leaky(conv.forward(x, update));
            fmap.push_back(x);
        }
        x = conv_post.forward(x, update);
        fmap.push_back(x);
        auto logits = torch::flatten(x, 1, -1);
        return {logits, fmap};
    }

    void append_parameters(std::vector<torch::Tensor>& output) const {
        for (const auto& conv : convs) {
            conv.append_parameters(output);
        }
        conv_post.append_parameters(output);
    }

    void write_state(const std::string& prefix,
                     std::unordered_map<std::string, torch::Tensor>& state) const {
        for (std::size_t index = 0; index < convs.size(); ++index) {
            convs[index].write_state(prefix + ".convs." + std::to_string(index), state);
        }
        conv_post.write_state(prefix + ".conv_post", state);
    }

    void load_state(const std::string& prefix,
                    const std::unordered_map<std::string, torch::Tensor>& state,
                    bool strict,
                    std::set<std::string>& used) {
        for (std::size_t index = 0; index < convs.size(); ++index) {
            convs[index].load_state(prefix + ".convs." + std::to_string(index), state, strict,
                                    used);
        }
        conv_post.load_state(prefix + ".conv_post", state, strict, used);
    }
};

/// infer/module/models.py::DiscriminatorP（5 × Conv2d + conv_post，1D→2D 折叠）。
struct DiscriminatorP {
    int64_t period = 2;
    std::vector<NormedConv> convs;
    NormedConv conv_post;

    static DiscriminatorP create(int64_t period, bool spectral, torch::Device device) {
        DiscriminatorP disc;
        disc.period = period;
        auto add = [&](int64_t in_channels, int64_t out_channels, int64_t kernel,
                       int64_t stride, int64_t padding) {
            disc.convs.push_back(NormedConv::make(/*rank=*/2, spectral, in_channels, out_channels,
                                                  0, kernel, 1, 1, stride, 1, 0, padding, 0, 1,
                                                  device));
        };
        add(1, 32, 5, 3, 2);
        add(32, 128, 5, 3, 2);
        add(128, 512, 5, 3, 2);
        add(512, 1024, 5, 3, 2);
        add(1024, 1024, 5, 1, 2);
        disc.conv_post = NormedConv::make(/*rank=*/2, spectral, 1024, 1, 0, 3, 1, 1, 1, 1, 0, 1, 0,
                                          1, device);
        return disc;
    }

    std::pair<torch::Tensor, Fmap> forward(const torch::Tensor& input, bool update) {
        auto x = input;
        const int64_t batch = x.size(0);
        const int64_t channels = x.size(1);
        int64_t length = x.size(2);
        if (length % period != 0) {
            // F.pad(x, (0, n_pad), "reflect")：3D 输入只 pad 最后一维（reflect）。
            const int64_t n_pad = period - (length % period);
            x = torch::reflection_pad1d(x, {0, n_pad});
            length += n_pad;
        }
        x = x.view({batch, channels, length / period, period});

        Fmap fmap;
        fmap.reserve(convs.size() + 1);
        for (auto& conv : convs) {
            x = leaky(conv.forward(x, update));
            fmap.push_back(x);
        }
        x = conv_post.forward(x, update);
        fmap.push_back(x);
        auto logits = torch::flatten(x, 1, -1);
        return {logits, fmap};
    }

    void append_parameters(std::vector<torch::Tensor>& output) const {
        for (const auto& conv : convs) {
            conv.append_parameters(output);
        }
        conv_post.append_parameters(output);
    }

    void write_state(const std::string& prefix,
                     std::unordered_map<std::string, torch::Tensor>& state) const {
        for (std::size_t index = 0; index < convs.size(); ++index) {
            convs[index].write_state(prefix + ".convs." + std::to_string(index), state);
        }
        conv_post.write_state(prefix + ".conv_post", state);
    }

    void load_state(const std::string& prefix,
                    const std::unordered_map<std::string, torch::Tensor>& state,
                    bool strict,
                    std::set<std::string>& used) {
        for (std::size_t index = 0; index < convs.size(); ++index) {
            convs[index].load_state(prefix + ".convs." + std::to_string(index), state, strict,
                                    used);
        }
        conv_post.load_state(prefix + ".conv_post", state, strict, used);
    }
};

std::vector<torch::Tensor> deduplicate(std::vector<torch::Tensor> parameters) {
    std::vector<torch::Tensor> unique;
    unique.reserve(parameters.size());
    std::set<const at::TensorImpl*> seen;
    for (auto& parameter : parameters) {
        if (!parameter.defined()) {
            continue;
        }
        if (seen.insert(parameter.unsafeGetTensorImpl()).second) {
            unique.push_back(std::move(parameter));
        }
    }
    return unique;
}

torch::Tensor zeros_scalar(torch::Device device) {
    return torch::zeros({}, float_options(device));
}

}  // namespace

// ============================================================================
// MultiPeriodDiscriminator
// ============================================================================

struct MultiPeriodDiscriminator::Impl {
    torch::Device device = torch::kCPU;
    bool training = true;  // Python nn.Module 默认 train 模式
    bool use_spectral_norm = false;
    DiscriminatorS scale;
    std::vector<DiscriminatorP> periods;

    int64_t count() const { return 1 + static_cast<int64_t>(periods.size()); }

    void append_parameters(std::vector<torch::Tensor>& output) const {
        scale.append_parameters(output);
        for (const auto& period : periods) {
            period.append_parameters(output);
        }
    }

    std::unordered_map<std::string, torch::Tensor> state_dict() const {
        std::unordered_map<std::string, torch::Tensor> state;
        scale.write_state("discriminators.0", state);
        for (std::size_t index = 0; index < periods.size(); ++index) {
            periods[index].write_state("discriminators." + std::to_string(index + 1), state);
        }
        return state;
    }

    void load_state_dict(const std::unordered_map<std::string, torch::Tensor>& state, bool strict) {
        std::set<std::string> used;
        scale.load_state("discriminators.0", state, strict, used);
        for (std::size_t index = 0; index < periods.size(); ++index) {
            periods[index].load_state("discriminators." + std::to_string(index + 1), state, strict,
                                      used);
        }
        if (strict) {
            if (used.size() != state.size()) {
                for (const auto& [key, tensor] : state) {
                    (void)tensor;
                    if (used.find(key) == used.end()) {
                        fail("state_dict 有多余的键：" + key);
                    }
                }
                fail("state_dict 键数量不匹配");
            }
        }
    }

    DiscriminatorOutput forward(const torch::Tensor& audio) {
        DiscriminatorOutput output;
        output.logits.reserve(static_cast<std::size_t>(count()));
        output.feats.reserve(static_cast<std::size_t>(count()));
        auto first = scale.forward(audio, training);
        output.logits.push_back(std::move(first.first));
        output.feats.push_back(std::move(first.second));
        for (auto& period : periods) {
            auto result = period.forward(audio, training);
            output.logits.push_back(std::move(result.first));
            output.feats.push_back(std::move(result.second));
        }
        return output;
    }
};

MultiPeriodDiscriminator::MultiPeriodDiscriminator(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

MultiPeriodDiscriminator::~MultiPeriodDiscriminator() = default;

MultiPeriodDiscriminator::MultiPeriodDiscriminator(MultiPeriodDiscriminator&&) noexcept = default;

MultiPeriodDiscriminator& MultiPeriodDiscriminator::operator=(MultiPeriodDiscriminator&&) noexcept =
    default;

std::unique_ptr<MultiPeriodDiscriminator> MultiPeriodDiscriminator::create(torch::Device device,
                                                                          bool use_spectral_norm) {
    return create_with_periods(device, {2, 3, 5, 7, 11, 17}, use_spectral_norm);
}

std::unique_ptr<MultiPeriodDiscriminator> MultiPeriodDiscriminator::create_with_periods(
    torch::Device device, std::vector<int64_t> periods, bool use_spectral_norm) {
    if (periods.empty()) {
        fail("create_with_periods：periods 不能为空");
    }
    auto impl = std::make_unique<Impl>();
    impl->device = device;
    impl->use_spectral_norm = use_spectral_norm;
    // 与 Python MultiPeriodDiscriminator 的构造顺序一致：先 DiscriminatorS，再按 period 顺序建 P。
    impl->scale = DiscriminatorS::create(use_spectral_norm, device);
    impl->periods.reserve(periods.size());
    for (const int64_t period : periods) {
        impl->periods.push_back(DiscriminatorP::create(period, use_spectral_norm, device));
    }
    return std::unique_ptr<MultiPeriodDiscriminator>(
        new MultiPeriodDiscriminator(std::move(impl)));
}

DiscriminatorOutput MultiPeriodDiscriminator::forward(const torch::Tensor& audio) {
    return impl_->forward(audio);
}

std::vector<torch::Tensor> MultiPeriodDiscriminator::parameters() const {
    std::vector<torch::Tensor> output;
    impl_->append_parameters(output);
    return deduplicate(std::move(output));
}

std::unordered_map<std::string, torch::Tensor> MultiPeriodDiscriminator::state_dict() const {
    return impl_->state_dict();
}

void MultiPeriodDiscriminator::load_state_dict(
    const std::unordered_map<std::string, torch::Tensor>& state, bool strict) {
    impl_->load_state_dict(state, strict);
}

torch::Device MultiPeriodDiscriminator::device() const {
    return impl_->device;
}

int64_t MultiPeriodDiscriminator::num_discriminators() const {
    return impl_->count();
}

void MultiPeriodDiscriminator::train_mode(bool training) {
    impl_->training = training;
}

bool MultiPeriodDiscriminator::training() const {
    return impl_->training;
}

// ============================================================================
// MultiPeriodDiscriminatorV2（官方 RVC v2 训练结构：1×S + 8×P）
// ============================================================================

MultiPeriodDiscriminatorV2::MultiPeriodDiscriminatorV2(
    std::unique_ptr<MultiPeriodDiscriminator> impl)
    : impl_(std::move(impl)) {}

MultiPeriodDiscriminatorV2::~MultiPeriodDiscriminatorV2() = default;

MultiPeriodDiscriminatorV2::MultiPeriodDiscriminatorV2(
    MultiPeriodDiscriminatorV2&&) noexcept = default;

MultiPeriodDiscriminatorV2& MultiPeriodDiscriminatorV2::operator=(
    MultiPeriodDiscriminatorV2&&) noexcept = default;

std::unique_ptr<MultiPeriodDiscriminatorV2> MultiPeriodDiscriminatorV2::create(
    torch::Device device, bool use_spectral_norm) {
    // MultiPeriodDiscriminatorV2：periods = [2, 3, 5, 7, 11, 17, 23, 37]
    auto base = MultiPeriodDiscriminator::create_with_periods(
        device, {2, 3, 5, 7, 11, 17, 23, 37}, use_spectral_norm);
    return std::unique_ptr<MultiPeriodDiscriminatorV2>(
        new MultiPeriodDiscriminatorV2(std::move(base)));
}

DiscriminatorOutput MultiPeriodDiscriminatorV2::forward(const torch::Tensor& audio) {
    return impl_->forward(audio);
}

std::vector<torch::Tensor> MultiPeriodDiscriminatorV2::parameters() const {
    return impl_->parameters();
}

std::unordered_map<std::string, torch::Tensor> MultiPeriodDiscriminatorV2::state_dict() const {
    return impl_->state_dict();
}

void MultiPeriodDiscriminatorV2::load_state_dict(
    const std::unordered_map<std::string, torch::Tensor>& state, bool strict) {
    impl_->load_state_dict(state, strict);
}

torch::Device MultiPeriodDiscriminatorV2::device() const {
    return impl_->device();
}

int64_t MultiPeriodDiscriminatorV2::num_discriminators() const {
    return impl_->num_discriminators();
}

void MultiPeriodDiscriminatorV2::train_mode(bool training) {
    impl_->train_mode(training);
}

bool MultiPeriodDiscriminatorV2::training() const {
    return impl_->training();
}

// ============================================================================
// MultiScaleDiscriminator
// ============================================================================

struct MultiScaleDiscriminator::Impl {
    torch::Device device = torch::kCPU;
    bool training = true;
    bool use_spectral_norm = false;
    std::vector<DiscriminatorS> scales;  // 3 个 scale

    void append_parameters(std::vector<torch::Tensor>& output) const {
        for (const auto& scale : scales) {
            scale.append_parameters(output);
        }
    }

    std::unordered_map<std::string, torch::Tensor> state_dict() const {
        std::unordered_map<std::string, torch::Tensor> state;
        for (std::size_t index = 0; index < scales.size(); ++index) {
            scales[index].write_state("discriminators." + std::to_string(index), state);
        }
        return state;
    }

    void load_state_dict(const std::unordered_map<std::string, torch::Tensor>& state, bool strict) {
        std::set<std::string> used;
        for (std::size_t index = 0; index < scales.size(); ++index) {
            scales[index].load_state("discriminators." + std::to_string(index), state, strict, used);
        }
        if (strict) {
            if (used.size() != state.size()) {
                for (const auto& [key, tensor] : state) {
                    (void)tensor;
                    if (used.find(key) == used.end()) {
                        fail("state_dict 有多余的键：" + key);
                    }
                }
                fail("state_dict 键数量不匹配");
            }
        }
    }

    DiscriminatorOutput forward(const torch::Tensor& audio) {
        DiscriminatorOutput output;
        output.logits.reserve(scales.size());
        output.feats.reserve(scales.size());
        torch::Tensor current = audio;
        for (std::size_t index = 0; index < scales.size(); ++index) {
            if (index != 0) {
                // nn.AvgPool1d(4, 2, 2)（count_include_pad=True，ceil_mode=False）
                current = torch::avg_pool1d(current, {4}, {2}, {2});
            }
            auto result = scales[index].forward(current, training);
            output.logits.push_back(std::move(result.first));
            output.feats.push_back(std::move(result.second));
        }
        return output;
    }
};

MultiScaleDiscriminator::MultiScaleDiscriminator(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

MultiScaleDiscriminator::~MultiScaleDiscriminator() = default;

MultiScaleDiscriminator::MultiScaleDiscriminator(MultiScaleDiscriminator&&) noexcept = default;

MultiScaleDiscriminator& MultiScaleDiscriminator::operator=(MultiScaleDiscriminator&&) noexcept =
    default;

std::unique_ptr<MultiScaleDiscriminator> MultiScaleDiscriminator::create(torch::Device device,
                                                                         bool use_spectral_norm) {
    auto impl = std::make_unique<Impl>();
    impl->device = device;
    impl->use_spectral_norm = use_spectral_norm;
    for (int64_t index = 0; index < 3; ++index) {
        impl->scales.push_back(DiscriminatorS::create(use_spectral_norm, device));
    }
    return std::unique_ptr<MultiScaleDiscriminator>(
        new MultiScaleDiscriminator(std::move(impl)));
}

DiscriminatorOutput MultiScaleDiscriminator::forward(const torch::Tensor& audio) {
    return impl_->forward(audio);
}

std::vector<torch::Tensor> MultiScaleDiscriminator::parameters() const {
    std::vector<torch::Tensor> output;
    impl_->append_parameters(output);
    return deduplicate(std::move(output));
}

std::unordered_map<std::string, torch::Tensor> MultiScaleDiscriminator::state_dict() const {
    return impl_->state_dict();
}

void MultiScaleDiscriminator::load_state_dict(
    const std::unordered_map<std::string, torch::Tensor>& state, bool strict) {
    impl_->load_state_dict(state, strict);
}

torch::Device MultiScaleDiscriminator::device() const {
    return impl_->device;
}

int64_t MultiScaleDiscriminator::num_discriminators() const {
    return static_cast<int64_t>(impl_->scales.size());
}

void MultiScaleDiscriminator::train_mode(bool training) {
    impl_->training = training;
}

bool MultiScaleDiscriminator::training() const {
    return impl_->training;
}

// ============================================================================
// GAN 损失（train/losses.py）
// ============================================================================

torch::Tensor feature_loss(const std::vector<std::vector<torch::Tensor>>& fmap_r,
                           const std::vector<std::vector<torch::Tensor>>& fmap_g) {
    const std::size_t discriminators = std::min(fmap_r.size(), fmap_g.size());
    torch::Tensor loss;
    for (std::size_t i = 0; i < discriminators; ++i) {
        const std::size_t layers = std::min(fmap_r[i].size(), fmap_g[i].size());
        for (std::size_t j = 0; j < layers; ++j) {
            auto r = fmap_r[i][j].detach().to(torch::kFloat32);
            auto g = fmap_g[i][j].to(torch::kFloat32);
            auto term = torch::mean(torch::abs(r - g));
            loss = loss.defined() ? loss + term : term;
        }
    }
    if (!loss.defined()) {
        return zeros_scalar(torch::kCPU);
    }
    return loss * 2.0;
}

DiscriminatorLoss discriminator_loss(const std::vector<torch::Tensor>& disc_real_outputs,
                                     const std::vector<torch::Tensor>& disc_generated_outputs) {
    DiscriminatorLoss result;
    const std::size_t count = std::min(disc_real_outputs.size(), disc_generated_outputs.size());
    result.real.reserve(count);
    result.fake.reserve(count);
    torch::Tensor loss;
    for (std::size_t index = 0; index < count; ++index) {
        auto real = disc_real_outputs[index].to(torch::kFloat32);
        auto fake = disc_generated_outputs[index].to(torch::kFloat32);
        auto real_loss = torch::mean(torch::pow(1.0 - real, 2));
        auto fake_loss = torch::mean(torch::pow(fake, 2));
        auto term = real_loss + fake_loss;
        loss = loss.defined() ? loss + term : term;
        result.real.push_back(real_loss.item<double>());
        result.fake.push_back(fake_loss.item<double>());
    }
    result.loss = loss.defined() ? loss : zeros_scalar(torch::kCPU);
    return result;
}

GeneratorLoss generator_loss(const std::vector<torch::Tensor>& disc_outputs) {
    GeneratorLoss result;
    result.values.reserve(disc_outputs.size());
    torch::Tensor loss;
    for (const auto& output : disc_outputs) {
        auto fake = output.to(torch::kFloat32);
        auto term = torch::mean(torch::pow(1.0 - fake, 2));
        result.values.push_back(term);
        loss = loss.defined() ? loss + term : term;
    }
    result.loss = loss.defined() ? loss : zeros_scalar(torch::kCPU);
    return result;
}

torch::Tensor feature_loss(const DiscriminatorOutput& real, const DiscriminatorOutput& fake) {
    return feature_loss(real.feats, fake.feats);
}

DiscriminatorLoss discriminator_loss(const DiscriminatorOutput& real,
                                     const DiscriminatorOutput& fake) {
    return discriminator_loss(real.logits, fake.logits);
}

GeneratorLoss generator_loss(const DiscriminatorOutput& fake) {
    return generator_loss(fake.logits);
}

}  // namespace rvc::train
} // extern "C++"
