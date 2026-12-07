#include "rvc/models/synthesizer.hpp"
#include "rvc/models/dml/ort_dml.hpp"

#include "detail/netg/flow.hpp"
#include "detail/netg/generator.hpp"
#include "detail/netg/text_encoder.hpp"
#include "rvc/models/weight_utils.hpp"

#include <algorithm>
#include <c10/core/ScalarType.h>
#include <format>
#include <stdexcept>
#include <string>
#include <utility>

namespace rvc::models {
namespace {

/// infer/module/models.py::infer 里的 0.66666 噪声缩放系数。
constexpr float kZpNoiseScale = 0.66666f;

/// 实时路径的 flow 前视：flow_head = max(head - 24, 0)，dec_head = head - flow_head。
constexpr int64_t kFlowContext = 24;

void require_rank(const torch::Tensor& tensor, int64_t rank, const char* name) {
    if (!tensor.defined() || tensor.dim() != rank) {
        throw std::runtime_error(std::string{"net_g input has wrong rank: "} + name);
    }
}

/// 浮点输入允许 float32 / float16（内部统一搬到 device() 并转成 dtype()）。
void require_floating(const torch::Tensor& tensor, const char* name) {
    const auto dtype = tensor.scalar_type();
    if (dtype != c10::ScalarType::Float && dtype != c10::ScalarType::Half) {
        throw std::invalid_argument(std::format("net_g 浮点输入只支持 float32/float16：{}（收到 {}）",
                                                name, c10::getScalarTypeAbbr(dtype)));
    }
}

void require_indices(const torch::Tensor& tensor, const char* name) {
    if (tensor.scalar_type() != c10::ScalarType::Long) {
        throw std::runtime_error(std::string{"net_g input must be int64: "} + name);
    }
}

/// 校验 to(device, dtype) 的目标组合。
///
/// 只支持 float32/float16；fp16 只支持 CUDA 设备——CPU 上 half 的 conv/linear/embedding
/// 内核不可用或极慢，数值也不可靠，因此直接拒绝而不是让后续算子在 CPU half 上失败。
void validate_device_dtype(torch::Device device, torch::ScalarType dtype) {
    if (dtype != at::kFloat && dtype != at::kHalf) {
        throw std::invalid_argument(std::format("Synthesizer 只支持 float32/float16，收到 {}",
                                                c10::getScalarTypeAbbr(dtype)));
    }
    if (dtype == at::kHalf && device.type() != at::kCUDA) {
        throw std::invalid_argument(
            "Synthesizer 的 fp16 推理只支持 CUDA 设备：CPU 上 half 卷积/矩阵乘/嵌入内核不可用或极慢，"
            "且数值不可靠；CPU 请用 float32（to(device) 等价于 to(device, kFloat32)）");
    }
}

/// 与 Python 切片 [start, start + length) 一致的钳位语义。
torch::Tensor slice_time(const torch::Tensor& tensor, int64_t dim, int64_t start, int64_t length) {
    const int64_t size = tensor.size(dim);
    const int64_t begin = std::clamp<int64_t>(start, 0, size);
    const int64_t end = std::clamp<int64_t>(start + length, begin, size);
    return tensor.slice(dim, begin, end);
}

}  // namespace

struct Synthesizer::Impl {
    /// 模型参数所在设备；load 后为 CPU，GPU 推理前由 to() 迁移。
    torch::Device device_ = torch::kCPU;
    /// 模型参数 dtype；load 后为 float32，to(device, dtype) 之后随之改变。
    torch::ScalarType dtype_ = torch::kFloat32;
    SynthesizerConfig config;
    torch::Tensor emb_g;  ///< [n_spk, gin_channels]
    detail::netg::TextEncoder text_encoder;
    detail::netg::ResidualCouplingBlock flow;
    detail::netg::Generator generator;

    void to(torch::Device device, torch::ScalarType dtype);
    Stages run(const torch::Tensor& phone,
               const torch::Tensor& phone_lengths,
               const torch::Tensor& pitch,
               const torch::Tensor& nsff0,
               const torch::Tensor& sid,
               const InferOptions& options) const;
};

void Synthesizer::Impl::to(torch::Device device, torch::ScalarType dtype) {
    // 先校验：CPU + fp16 等非法组合必须在改动任何参数之前抛错。
    validate_device_dtype(device, dtype);
    device_ = device;
    dtype_ = dtype;
    emb_g = detail::netg::move_tensor(emb_g, device, dtype);
    text_encoder.to(device, dtype);
    flow.to(device, dtype);
    generator.to(device, dtype);
}

Synthesizer::Stages Synthesizer::Impl::run(const torch::Tensor& phone,
                                           const torch::Tensor& phone_lengths,
                                           const torch::Tensor& pitch,
                                           const torch::Tensor& nsff0,
                                           const torch::Tensor& sid,
                                           const InferOptions& options) const {
    torch::NoGradGuard guard;

    // ---- 输入校验（Python 侧这些约定由 pipeline 保证）----
    require_rank(phone, 3, "phone");
    require_floating(phone, "phone");
    require_rank(sid, 1, "sid");
    require_indices(sid, "sid");
    if (phone.size(0) != sid.size(0)) {
        throw std::runtime_error("net_g: batch size of phone and sid differ");
    }
    if (phone_lengths.numel() != sid.size(0)) {
        throw std::runtime_error("net_g: phone_lengths must have one entry per batch item");
    }

    // ---- 输入可能来自任意设备：浮点输入统一搬到 device_ 并转成 dtype_；
    //      整数输入（pitch/sid/lengths）保持 int64，只搬设备。推理全程只在 device_ 上计算。
    const auto phone_device = phone.to(device_).to(dtype_);
    const auto lengths_device = phone_lengths.to(device_);
    const auto sid_device = sid.to(device_);

    const bool use_pitch = config.if_f0 != 0;
    torch::Tensor f0;
    std::optional<torch::Tensor> pitch_arg;
    if (use_pitch) {
        require_rank(pitch, 2, "pitch");
        require_indices(pitch, "pitch");
        require_rank(nsff0, 2, "nsff0");
        require_floating(nsff0, "nsff0");
        if (pitch.size(0) != phone.size(0) || nsff0.size(0) != phone.size(0)) {
            throw std::runtime_error("net_g: pitch/nsff0 batch size mismatch");
        }
        pitch_arg = pitch.to(device_);
        // f0/nsff0 是 SineGen 的相位输入：相位累积对量化极敏感，内部始终保持 float32
        // （Python 的 fp16 路径同样把 fp32 的 pitchf 交给 SineGen，只在进 l_linear 前
        // cast 成 half）。因此这里不做 half 量化，只搬设备。
        f0 = nsff0.to(device_).to(torch::kFloat32);
    }

    // ---- g = emb_g(sid).unsqueeze(-1) ----
    auto g = detail::netg::embedding_forward(emb_g, sid_device).unsqueeze(-1);  // [b, gin, 1]

    // ---- enc_p → m_p / logs_p / x_mask ----
    const bool realtime = options.skip_head.has_value() && options.return_length.has_value();
    int64_t head = 0;
    int64_t length = 0;
    int64_t flow_head = 0;
    int64_t dec_head = 0;
    if (realtime) {
        head = *options.skip_head;
        length = *options.return_length;
        flow_head = std::max<int64_t>(head - kFlowContext, 0);
        dec_head = head - flow_head;
    }
    auto encoded = text_encoder.forward(phone_device, pitch_arg, lengths_device,
                                        realtime ? std::optional<int64_t>{flow_head} : std::nullopt,
                                        options.directml ? &options.directml->encoder : nullptr);

    // ---- z_p = (m_p + exp(logs_p) * noise * 0.66666) * x_mask ----
    // 显式注入的噪声必须已经在模型 device()/dtype() 上（不自动搬；与算子的要求一致，
    // 这里提前给出可读的错误）。
    torch::Tensor noise;
    if (options.noise.defined()) {
        if (options.noise.sizes() != encoded.m.sizes()) {
            throw std::runtime_error("net_g: InferOptions.noise must match enc_p output shape");
        }
        if (options.noise.scalar_type() != dtype_) {
            throw std::invalid_argument(std::format(
                "net_g: InferOptions.noise 的 dtype 必须等于模型 dtype（{}），收到 {}",
                c10::getScalarTypeAbbr(dtype_),
                c10::getScalarTypeAbbr(options.noise.scalar_type())));
        }
        if (options.noise.device().type() != device_.type()) {
            throw std::invalid_argument(
                "net_g: InferOptions.noise 必须与模型同 device（不自动搬）");
        }
        noise = options.noise;
    } else {
        // randn_like 继承 m_p 的 dtype/device（fp16 时为 half 噪声，与 Python randn_like 一致）。
        noise = torch::randn_like(encoded.m);
    }
    auto z_p = (encoded.m + torch::exp(encoded.logs) * noise * kZpNoiseScale) * encoded.x_mask;

    // ---- flow reverse ----
    auto z = options.directml ? options.directml->flow({z_p, encoded.x_mask, g}) : flow.reverse(z_p, encoded.x_mask, g);
    auto x_mask = encoded.x_mask;
    if (realtime) {
        z = slice_time(z, 2, dec_head, length);
        x_mask = slice_time(x_mask, 2, dec_head, length);
        if (f0.defined()) {
            f0 = slice_time(f0, 1, head, length);
        }
    }

    // ---- dec ----
    if (options.source_noise.defined()) {
        if (options.source_noise.scalar_type() != torch::kFloat32 &&
            options.source_noise.scalar_type() != dtype_) {
            throw std::invalid_argument(std::format(
                "net_g: InferOptions.source_noise 的 dtype 必须是 float32 或模型 dtype（{}），收到 {}",
                c10::getScalarTypeAbbr(dtype_),
                c10::getScalarTypeAbbr(options.source_noise.scalar_type())));
        }
        if (options.source_noise.device().type() != device_.type()) {
            throw std::invalid_argument(
                "net_g: InferOptions.source_noise 必须与模型同 device（不自动搬）");
        }
    }
    const std::optional<torch::Tensor> f0_arg =
        f0.defined() ? std::optional<torch::Tensor>{f0} : std::nullopt;
    auto audio = generator.forward(z * x_mask, f0_arg, g, options.source_noise,
                                   options.return_length2, options.directml ? &options.directml->decoder : nullptr);

    return Stages{encoded.m, encoded.logs, z_p, z, x_mask, audio};
}

Synthesizer::Synthesizer(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

Synthesizer::~Synthesizer() = default;

Synthesizer::Synthesizer(Synthesizer&&) noexcept = default;

Synthesizer& Synthesizer::operator=(Synthesizer&&) noexcept = default;

std::expected<std::unique_ptr<Synthesizer>, std::string> Synthesizer::load(
    const io::Checkpoint& checkpoint) {
    try {
        auto config = parse_synthesizer_config(checkpoint);
        if (!config) {
            return std::unexpected(config.error());
        }
        // 权重拷贝是浅拷贝（Tensor 引用计数），折叠 weight_g/weight_v 是原地修改。
        // RVC 生成器的 weight_norm 全部是 PyTorch 默认 dim=0（dec.ups/dec.resblocks/flow.enc）。
        // 检查点权重可能以 float16 存储（官方 process_ckpt.savee / download 布局都是 half）；
        // Synthesizer 的文档语义是「load 后 CPU + float32」，这里先统一转 float32 再折叠
        // weight_norm（CPU 上 half 的 norm/mul 内核不可用且数值不可靠）。
        auto weights = checkpoint.weight;
        for (auto& [name, tensor] : weights) {
            (void)name;
            if (tensor.defined() && tensor.scalar_type() != torch::kFloat32) {
                tensor = tensor.to(torch::kFloat32);
            }
        }
        const auto folded = fold_weight_norm(weights);
        if (folded == 0) {
            return std::unexpected("synthesizer: checkpoint has no weight_norm pairs to fold");
        }
        if (has_weight_norm(weights)) {
            return std::unexpected("synthesizer: some weight_norm pairs could not be folded");
        }

        auto impl = std::make_unique<Impl>();
        impl->config = *config;
        impl->emb_g = detail::netg::require(weights, "emb_g.weight");
        impl->text_encoder = detail::netg::TextEncoder::load(weights, impl->config);
        impl->flow = detail::netg::ResidualCouplingBlock::load(weights, impl->config);
        impl->generator = detail::netg::Generator::load(weights, impl->config);
        return std::unique_ptr<Synthesizer>{new Synthesizer(std::move(impl))};
    } catch (const std::exception& error) {
        return std::unexpected(std::string{"failed to load synthesizer: "} + error.what());
    }
}

Synthesizer::Stages Synthesizer::infer_stages(const torch::Tensor& phone,
                                               const torch::Tensor& phone_lengths,
                                               const torch::Tensor& pitch,
                                               const torch::Tensor& nsff0,
                                               const torch::Tensor& sid,
                                               const InferOptions& options) const {
    return impl_->run(phone, phone_lengths, pitch, nsff0, sid, options);
}

torch::Tensor Synthesizer::infer(const torch::Tensor& phone,
                                 const torch::Tensor& phone_lengths,
                                 const torch::Tensor& pitch,
                                 const torch::Tensor& nsff0,
                                 const torch::Tensor& sid,
                                 const InferOptions& options) const {
    return impl_->run(phone, phone_lengths, pitch, nsff0, sid, options).audio;
}

void Synthesizer::to(torch::Device device) {
    // 保持旧语义：设备迁移 + float32。
    to(device, torch::kFloat32);
}

void Synthesizer::to(torch::Device device, torch::ScalarType dtype) {
    impl_->to(device, dtype);
}

torch::Device Synthesizer::device() const {
    return impl_->device_;
}

torch::ScalarType Synthesizer::dtype() const {
    return impl_->dtype_;
}

dml::SynthNetworks Synthesizer::directml_networks(dml::DmlBackend& backend) const {
    auto decoder = backend.open_network(impl_->generator.decoder_graph(), "vocoder");
    const bool has_speaker = impl_->generator.has_conditioning();
    const bool has_f0 = impl_->config.if_f0 != 0;
    return {backend.open_network(impl_->text_encoder.directml_graph(), "text_encoder"),
            backend.open_network(impl_->flow.directml_graph(), "reverse_flow"),
            [decoder=std::move(decoder),has_speaker,has_f0](const torch::Tensor& x, const torch::Tensor& g,
                                                            const torch::Tensor& source) {
                std::vector<torch::Tensor> inputs{x};
                if (has_speaker) inputs.push_back(g);
                if (has_f0) inputs.push_back(source);
                return decoder(inputs);
            }};
}

const SynthesizerConfig& Synthesizer::config() const {
    return impl_->config;
}

}  // namespace rvc::models
