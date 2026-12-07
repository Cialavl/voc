#include "rvc/train/posterior_encoder.hpp"

#include "models/detail/netg/common.hpp"
#include "models/detail/netg/flow.hpp"

#include <torch/nn/functional.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rvc::train {
namespace {

using rvc::models::detail::netg::Conv1dParams;
using rvc::models::detail::netg::WeightMap;
using rvc::models::detail::netg::WnParams;

/// modules.WN 的 dilation_rate 在官方 SynthesizerTrn 里固定传 1（PosteriorEncoder 构造参数）。
constexpr int64_t kDilationRate = 1;

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error("posterior_encoder: " + message);
}

bool ends_with(std::string_view text, std::string_view suffix) {
    return text.size() >= suffix.size() &&
           text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0;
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

/// 训练侧 weight_norm 折叠（保留 autograd）：w = v * (g / ||v||_2, dim=0)。
/// 表达式与 rvc::models::fold_weight_norm 及推理链逐位一致。
WeightMap fold_weight_norm_pairs(const WeightMap& raw) {
    WeightMap folded = raw;
    std::vector<std::string> g_keys;
    g_keys.reserve(folded.size() / 2);
    for (const auto& [name, tensor] : folded) {
        (void)tensor;
        if (ends_with(name, "weight_g")) {
            g_keys.push_back(name);
        }
    }
    for (const auto& g_key : g_keys) {
        constexpr std::string_view kG = "weight_g";
        constexpr std::string_view kV = "weight_v";
        const std::string base = g_key.substr(0, g_key.size() - kG.size());
        const std::string v_key = base + std::string{kV};
        const auto v_it = folded.find(v_key);
        if (v_it == folded.end()) {
            fail("weight_g 缺少对应的 weight_v：" + g_key);
        }
        const auto g = folded.at(g_key);
        const auto v = v_it->second;
        torch::Tensor g_broadcast = g;
        if (g.dim() != v.dim()) {
            std::vector<int64_t> shape(static_cast<std::size_t>(v.dim()), 1);
            shape[0] = g.numel();
            g_broadcast = g.reshape(shape);
        }
        folded[base + "weight"] = v * (g_broadcast / norm_except_dim0(v));
        folded.erase(g_key);
        folded.erase(v_key);
    }
    return folded;
}

/// 从折叠后的权重表组装 Conv1dParams（不做任何 CPU 中转 / dtype 转换，保住 autograd）。
Conv1dParams conv_from(const WeightMap& folded,
                       const std::string& prefix,
                       int64_t padding,
                       int64_t stride = 1,
                       int64_t dilation = 1,
                       int64_t groups = 1) {
    Conv1dParams conv;
    const auto weight_it = folded.find(prefix + ".weight");
    if (weight_it == folded.end()) {
        fail("缺少权重：" + prefix + ".weight");
    }
    conv.weight = weight_it->second;
    if (!conv.weight.defined() || conv.weight.dim() != 3) {
        fail("conv1d 权重必须是 3 维：" + prefix + ".weight");
    }
    const auto bias_it = folded.find(prefix + ".bias");
    if (bias_it != folded.end()) {
        conv.bias = bias_it->second;
    }
    conv.padding = padding;
    conv.stride = stride;
    conv.dilation = dilation;
    conv.groups = groups;
    return conv;
}

int64_t count_layers(const WeightMap& folded, const std::string& prefix) {
    int64_t count = 0;
    while (folded.find(prefix + std::to_string(count) + ".weight") != folded.end()) {
        ++count;
    }
    return count;
}

struct EncoderParams {
    Conv1dParams pre;   ///< 1x1 Conv1d（hidden → in? 实际 in_channels → hidden）
    WnParams wn;        ///< modules.WN
    Conv1dParams proj;  ///< 1x1 Conv1d（hidden → 2*out）
};

/// 从折叠后的权重表构建 enc_q 三部分（同时校验通道数/层数一致性）。
EncoderParams build_encoder_params(const WeightMap& raw) {
    const WeightMap folded = fold_weight_norm_pairs(raw);
    EncoderParams params;
    params.pre = conv_from(folded, "pre", /*padding=*/0);
    params.proj = conv_from(folded, "proj", /*padding=*/0);
    if (!params.pre.bias.defined() || !params.proj.bias.defined()) {
        fail("enc_q.pre / enc_q.proj 必须带 bias");
    }

    params.wn.cond_layer = conv_from(folded, "enc.cond_layer", /*padding=*/0);
    const int64_t n_layers = count_layers(folded, "enc.in_layers.");
    const int64_t n_res_skip = count_layers(folded, "enc.res_skip_layers.");
    if (n_layers <= 0 || n_res_skip != n_layers) {
        fail("enc_q.enc.in_layers / res_skip_layers 层数不匹配");
    }
    const int64_t hidden = params.pre.out_channels();
    const int64_t kernel = folded.at("enc.in_layers.0.weight").size(2);
    if (kernel % 2 == 0) {
        fail("enc_q WN 的卷积核必须是奇数");
    }
    params.wn.hidden_channels = hidden;
    params.wn.in_layers.reserve(static_cast<std::size_t>(n_layers));
    params.wn.res_skip_layers.reserve(static_cast<std::size_t>(n_layers));
    for (int64_t index = 0; index < n_layers; ++index) {
        const int64_t dilation =
            static_cast<int64_t>(std::pow(static_cast<double>(kDilationRate),
                                          static_cast<double>(index)));
        const int64_t padding = (kernel * dilation - dilation) / 2;
        auto in_layer = conv_from(folded, "enc.in_layers." + std::to_string(index), padding,
                                  /*stride=*/1, dilation);
        auto res_skip = conv_from(folded, "enc.res_skip_layers." + std::to_string(index), 0);
        if (in_layer.kernel_size() != kernel) {
            fail("enc_q WN in_layers 的卷积核大小不一致");
        }
        if (in_layer.in_channels() != hidden || in_layer.out_channels() != 2 * hidden) {
            fail("enc_q WN in_layers 通道数不符（期望 " + std::to_string(hidden) + " -> " +
                 std::to_string(2 * hidden) + "）");
        }
        // 与 HiFi-GAN / modules.WN 一致：最后一层的 res_skip 输出 hidden（只写 output），
        // 其余层输出 2*hidden（一半 residual 回 x，一半写到 output）。
        const int64_t expected_res_skip_out = (index == n_layers - 1) ? hidden : 2 * hidden;
        if (res_skip.in_channels() != hidden || res_skip.out_channels() != expected_res_skip_out) {
            fail("enc_q WN res_skip_layers 通道数不符（layer " + std::to_string(index) +
                 "，期望 out=" + std::to_string(expected_res_skip_out) + "，实际 out=" +
                 std::to_string(res_skip.out_channels()) + "）");
        }
        params.wn.in_layers.push_back(std::move(in_layer));
        params.wn.res_skip_layers.push_back(std::move(res_skip));
    }
    if (params.wn.cond_layer.in_channels() <= 0 ||
        params.wn.cond_layer.out_channels() != 2 * hidden * n_layers) {
        fail("enc_q WN cond_layer 形状不符");
    }
    if (params.proj.in_channels() != hidden || params.proj.out_channels() % 2 != 0) {
        fail("enc_q.proj 形状不符");
    }
    return params;
}

/// 从检查点里抽取 enc_q.* 权重（键去掉 "enc_q." 前缀）。
WeightMap extract_enc_q_weights(const rvc::io::Checkpoint& checkpoint) {
    WeightMap raw;
    for (const auto& [name, tensor] : checkpoint.weight) {
        constexpr std::string_view kPrefix = "enc_q.";
        if (name.rfind(kPrefix, 0) == 0) {
            raw.emplace(name.substr(kPrefix.size()), tensor);
        }
    }
    if (!raw.empty()) {
        return raw;
    }
    // download 格式（{"model": state_dict, "iteration", "learning_rate"}）
    const auto it = checkpoint.metadata.find("model");
    if (it != checkpoint.metadata.end() && it->second.is_dict()) {
        for (const auto& [key, value] : it->second.as_dict()) {
            if (!key.is_string() || !value.is_tensor()) {
                continue;
            }
            const std::string& name = key.as_string();
            constexpr std::string_view kPrefix = "enc_q.";
            if (name.rfind(kPrefix, 0) == 0) {
                raw.emplace(name.substr(kPrefix.size()), value.as_tensor());
            }
        }
    }
    return raw;
}

/// 校验 enc_q 权重键集合恰好是 Python 的 enc_q.state_dict() 键（缺/多都报错）。
void validate_key_set(const WeightMap& raw) {
    if (raw.empty()) {
        fail("enc_q 权重为空");
    }
    int64_t n_layers = 0;
    while (raw.find("enc.in_layers." + std::to_string(n_layers) + ".weight_g") != raw.end()) {
        ++n_layers;
    }
    const int64_t n_res_skip = [&]() {
        int64_t count = 0;
        while (raw.find("enc.res_skip_layers." + std::to_string(count) + ".weight_g") !=
               raw.end()) {
            ++count;
        }
        return count;
    }();
    if (n_layers <= 0) {
        fail("enc_q 缺少 enc.in_layers.*.weight_g");
    }
    if (n_res_skip != n_layers) {
        fail("enc_q 的 enc.in_layers / enc.res_skip_layers 层数不一致（" +
             std::to_string(n_layers) + " vs " + std::to_string(n_res_skip) + "）");
    }
    std::set<std::string> expected = {
        "pre.weight", "pre.bias", "proj.weight", "proj.bias",
        "enc.cond_layer.weight_g", "enc.cond_layer.weight_v", "enc.cond_layer.bias",
    };
    for (int64_t index = 0; index < n_layers; ++index) {
        const std::string in_prefix = "enc.in_layers." + std::to_string(index);
        const std::string res_prefix = "enc.res_skip_layers." + std::to_string(index);
        for (const auto& suffix : {".weight_g", ".weight_v", ".bias"}) {
            expected.insert(in_prefix + suffix);
            expected.insert(res_prefix + suffix);
        }
    }
    for (const auto& [name, tensor] : raw) {
        (void)tensor;
        if (expected.find(name) == expected.end()) {
            fail("enc_q 出现无法识别的权重键：" + name);
        }
    }
    for (const auto& name : expected) {
        if (raw.find(name) == raw.end()) {
            fail("enc_q 缺少权重键：" + name);
        }
    }
}

/// 生成可训练参数表（保持原始 schema：weight_g/weight_v 或普通 weight/bias）。
std::expected<WeightMap, std::string> prepare_trainables(const WeightMap& raw,
                                                         torch::Device device) {
    WeightMap params;
    params.reserve(raw.size());
    for (const auto& [name, tensor] : raw) {
        if (!tensor.defined()) {
            return std::unexpected("enc_q 权重未定义：" + name);
        }
        if (!tensor.is_floating_point()) {
            return std::unexpected("enc_q 权重不是浮点：" + name);
        }
        // fp16/fp32 → float32；clone 独占存储；移到 device；叶子可训练。
        auto param = tensor.detach().to(torch::kFloat32).contiguous().clone().to(device);
        param.set_requires_grad(true);
        params.emplace(name, param);
    }
    return params;
}

class Collector {
 public:
    void add(const torch::Tensor& tensor) {
        if (!tensor.defined()) {
            return;
        }
        if (seen_.insert(tensor.unsafeGetTensorImpl()).second) {
            tensors_.push_back(tensor);
        }
    }
    std::vector<torch::Tensor> take() { return std::move(tensors_); }

 private:
    std::vector<torch::Tensor> tensors_;
    std::set<const at::TensorImpl*> seen_;
};

}  // namespace

// ============================================================================
// PosteriorEncoder
// ============================================================================

struct PosteriorEncoder::Impl {
    torch::Device device = torch::kCPU;
    WeightMap weights;                ///< 原始 schema（weight_g/weight_v/weight/bias）
    std::vector<torch::Tensor> params;  ///< 去重后的可训练参数
    int64_t in_channels = 0;
    int64_t out_channels = 0;
    int64_t hidden_channels = 0;
    int64_t gin_channels = 0;
    int64_t num_layers = 0;
    int64_t kernel_size = 0;
    bool training = false;

    Output forward(const torch::Tensor& spec,
                   const torch::Tensor& spec_lengths,
                   const torch::Tensor& g,
                   const torch::Tensor& noise) const;
};

PosteriorEncoder::Output PosteriorEncoder::Impl::forward(const torch::Tensor& spec,
                                                         const torch::Tensor& spec_lengths,
                                                         const torch::Tensor& g,
                                                         const torch::Tensor& noise) const {
    TORCH_CHECK(spec.defined() && spec.dim() == 3,
                "PosteriorEncoder::forward: spec 需要 [B, in_channels, T]");
    const auto spec_local = spec.detach().to(device).to(torch::kFloat32);
    const int64_t batch = spec_local.size(0);
    const int64_t frames = spec_local.size(2);
    TORCH_CHECK(spec_local.size(1) == in_channels,
                "PosteriorEncoder::forward: spec 通道数应为 " + std::to_string(in_channels) +
                    "（线性谱 filter_length/2+1），实际 " + std::to_string(spec_local.size(1)));

    const auto lengths = spec_lengths.detach().to(device).to(torch::kLong).reshape({-1});
    TORCH_CHECK(lengths.numel() == batch, "PosteriorEncoder::forward: spec_lengths 必须是 [B]");

    // 每步从 weight_g/weight_v 折叠（保留 autograd；与推理 load 的折叠表达式逐位一致）。
    const auto folded = fold_weight_norm_pairs(weights);
    const auto encoder = build_encoder_params(folded);

    auto y_mask = rvc::models::detail::netg::sequence_mask(lengths.clamp_max(frames), frames)
                      .unsqueeze(1)
                      .to(torch::kFloat32);
    auto x = rvc::models::detail::netg::conv1d_forward(spec_local, encoder.pre) * y_mask;

    std::optional<torch::Tensor> g_arg;
    if (gin_channels > 0) {
        TORCH_CHECK(g.defined() && g.dim() == 3 && g.size(0) == batch &&
                        g.size(1) == gin_channels && g.size(2) == 1,
                    "PosteriorEncoder::forward: g 需要 [B, " + std::to_string(gin_channels) +
                        ", 1]");
        g_arg = g.detach().to(device).to(torch::kFloat32);
    }
    x = rvc::models::detail::netg::wn_forward(encoder.wn, x, y_mask, g_arg);

    const auto stats = rvc::models::detail::netg::conv1d_forward(x, encoder.proj) * y_mask;
    auto m_q = stats.slice(1, 0, out_channels);
    auto logs_q = stats.slice(1, out_channels, 2 * out_channels);

    torch::Tensor noise_local;
    if (noise.defined()) {
        noise_local = noise.detach().to(device).to(torch::kFloat32);
        TORCH_CHECK(noise_local.sizes() == m_q.sizes(),
                    "PosteriorEncoder::forward: noise 形状应为 [B, out_channels, T]");
    } else {
        noise_local = torch::randn_like(m_q);
    }
    auto z = (m_q + noise_local * torch::exp(logs_q)) * y_mask;
    return Output{z, m_q, logs_q, y_mask};
}

PosteriorEncoder::PosteriorEncoder(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

PosteriorEncoder::~PosteriorEncoder() = default;

PosteriorEncoder::PosteriorEncoder(PosteriorEncoder&&) noexcept = default;

PosteriorEncoder& PosteriorEncoder::operator=(PosteriorEncoder&&) noexcept = default;

std::expected<std::unique_ptr<PosteriorEncoder>, std::string> PosteriorEncoder::load(
    const rvc::io::Checkpoint& checkpoint, torch::Device device) {
    const auto raw = extract_enc_q_weights(checkpoint);
    if (raw.empty()) {
        return std::unexpected(
            "检查点中没有 enc_q.* 权重（weight 与 metadata[\"model\"] 里都没找到；"
            "推理格式 *_infer.pth 已删掉 enc_q，请用训练格式 .pth 或 pretrained_v2/*.pth）");
    }
    try {
        validate_key_set(raw);
        auto weights = prepare_trainables(raw, device);
        if (!weights) {
            return std::unexpected(weights.error());
        }
        auto impl = std::make_unique<Impl>();
        impl->device = device;
        impl->weights = std::move(*weights);

        // 构造期校验：折叠一次并组装（不建 autograd 图），同时确定形状参数。
        {
            torch::NoGradGuard no_grad;
            const auto encoder = build_encoder_params(impl->weights);
            impl->in_channels = encoder.pre.in_channels();
            impl->out_channels = encoder.proj.out_channels() / 2;
            impl->hidden_channels = encoder.pre.out_channels();
            impl->gin_channels = encoder.wn.cond_layer.in_channels();
            impl->num_layers = static_cast<int64_t>(encoder.wn.in_layers.size());
            impl->kernel_size = encoder.wn.in_layers.front().kernel_size();
            if (impl->in_channels <= 0 || impl->out_channels <= 0 || impl->num_layers <= 0) {
                return std::unexpected("enc_q 权重形状异常（in/out/n_layers <= 0）");
            }
        }

        // 参数顺序必须确定（与 unordered_map 迭代序无关）：官方 ckpt 的 AdamW state 按参数序号
        // 保存，续训时按同一顺序恢复；按名字排序保证「从头训练」与「从检查点恢复」顺序一致。
        Collector collector;
        std::vector<std::string> weight_names;
        weight_names.reserve(impl->weights.size());
        for (const auto& [name, tensor] : impl->weights) {
            (void)tensor;
            weight_names.push_back(name);
        }
        std::sort(weight_names.begin(), weight_names.end());
        for (const std::string& name : weight_names) {
            collector.add(impl->weights.at(name));
        }
        impl->params = collector.take();
        if (impl->params.size() != impl->weights.size()) {
            return std::unexpected("enc_q 可训练参数去重后数量与 state_dict 不一致");
        }
        return std::unique_ptr<PosteriorEncoder>(new PosteriorEncoder(std::move(impl)));
    } catch (const std::exception& error) {
        return std::unexpected(std::string{"创建 PosteriorEncoder 失败："} + error.what());
    }
}

PosteriorEncoder::Output PosteriorEncoder::forward(const torch::Tensor& spec,
                                                   const torch::Tensor& spec_lengths,
                                                   const torch::Tensor& g,
                                                   const torch::Tensor& noise) const {
    if (impl_ == nullptr) {
        throw std::runtime_error("PosteriorEncoder::forward called on a moved-from model");
    }
    return impl_->forward(spec, spec_lengths, g, noise);
}

std::vector<torch::Tensor> PosteriorEncoder::parameters() const {
    if (impl_ == nullptr) {
        throw std::runtime_error("PosteriorEncoder::parameters called on a moved-from model");
    }
    return impl_->params;
}

std::unordered_map<std::string, torch::Tensor> PosteriorEncoder::state_dict() const {
    if (impl_ == nullptr) {
        throw std::runtime_error("PosteriorEncoder::state_dict called on a moved-from model");
    }
    return impl_->weights;
}

torch::Device PosteriorEncoder::device() const { return impl_->device; }

int64_t PosteriorEncoder::in_channels() const { return impl_->in_channels; }

int64_t PosteriorEncoder::out_channels() const { return impl_->out_channels; }

int64_t PosteriorEncoder::hidden_channels() const { return impl_->hidden_channels; }

int64_t PosteriorEncoder::gin_channels() const { return impl_->gin_channels; }

int64_t PosteriorEncoder::num_layers() const { return impl_->num_layers; }

int64_t PosteriorEncoder::kernel_size() const { return impl_->kernel_size; }

void PosteriorEncoder::train_mode(bool training) { impl_->training = training; }

bool PosteriorEncoder::training() const { return impl_->training; }

// ============================================================================
// KL 损失（train/losses.py::kl_loss）
// ============================================================================

torch::Tensor kl_loss(const torch::Tensor& z_p,
                      const torch::Tensor& logs_q,
                      const torch::Tensor& m_p,
                      const torch::Tensor& logs_p,
                      const torch::Tensor& z_mask) {
    TORCH_CHECK(z_p.defined() && logs_q.defined() && m_p.defined() && logs_p.defined() &&
                    z_mask.defined(),
                "kl_loss: 输入张量必须全部定义");
    auto z_p_local = z_p.to(torch::kFloat32);
    auto logs_q_local = logs_q.to(torch::kFloat32);
    auto m_p_local = m_p.to(torch::kFloat32);
    auto logs_p_local = logs_p.to(torch::kFloat32);
    auto z_mask_local = z_mask.to(torch::kFloat32);

    auto kl = logs_p_local - logs_q_local - 0.5;
    kl = kl + 0.5 * torch::pow(z_p_local - m_p_local, 2) * torch::exp(-2.0 * logs_p_local);
    const auto numerator = (kl * z_mask_local).sum();
    const auto denominator = z_mask_local.sum();
    TORCH_CHECK(denominator.item<double>() > 0.0,
                "kl_loss: z_mask.sum() 必须大于 0（否则 Python 会得到 nan/inf）");
    return numerator / denominator;
}

}  // namespace rvc::train
