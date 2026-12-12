module;
#include <torch/types.h>

export module rvc.models.detail.netg;
import std;
export import rvc.models.dml;
export import rvc.models.synthesizer_config;

export extern "C++" {

// net_g（VITS 生成器）推理用的小工具：
//   * WeightMap：折叠 weight_norm 之后的 state_dict（键名与 Python 一致）；
//   * Conv/Linear/LayerNorm 参数结构 + ATen 调用封装。
//
// 这里刻意不继承 torch::nn::Module：推理图是手写的 functional 前向，
// 参数在 load 阶段一次性取出（weight_norm 已折叠），避免 torch::nn 的额外状态。

namespace rvc::models::detail::netg {

/// 折叠 weight_norm 之后的生成器权重表（键 = Python state_dict 名）。
using WeightMap = std::unordered_map<std::string, torch::Tensor>;

/// 普通 1-D 卷积（weight_norm 已折叠成 weight）。
struct Conv1dParams {
    torch::Tensor weight;  ///< [out, in, kernel]
    torch::Tensor bias;    ///< [out]；无 bias 的层（dec.conv_post）为 undefined
    std::int64_t stride = 1;
    std::int64_t padding = 0;
    std::int64_t dilation = 1;
    std::int64_t groups = 1;

    std::int64_t kernel_size() const { return weight.size(2); }
    std::int64_t in_channels() const { return weight.size(1); }
    std::int64_t out_channels() const { return weight.size(0); }
};

/// 转置 1-D 卷积（dec 上采样用，weight_norm 已折叠）。
struct ConvTranspose1dParams {
    torch::Tensor weight;  ///< [in, out, kernel]
    torch::Tensor bias;    ///< [out]；undefined 表示无 bias
    std::int64_t stride = 1;
    std::int64_t padding = 0;

    std::int64_t kernel_size() const { return weight.size(2); }
    std::int64_t in_channels() const { return weight.size(0); }
    std::int64_t out_channels() const { return weight.size(1); }
};

/// nn.Linear（enc_p.emb_phone / dec.m_source.l_linear）。
struct LinearParams {
    torch::Tensor weight;  ///< [out, in]
    torch::Tensor bias;    ///< [out] 或 undefined
};

/// 自定义 LayerNorm（infer/module/modules.py::LayerNorm）的仿射参数。
struct LayerNormParams {
    torch::Tensor gamma;
    torch::Tensor beta;
};

/// 构造/校验失败时抛出（Synthesizer::load 会转成 std::expected 的错误串）。
[[noreturn]] void fail(const std::string& message);

/// 把（可能 undefined 的）张量迁到 device 并转换成 dtype；undefined 原样返回。
/// 推理路径只做设备/dtype 搬迁，不做任何 CPU 中转。
inline torch::Tensor move_tensor(const torch::Tensor& tensor, torch::Device device,
                                 torch::ScalarType dtype) {
    return tensor.defined() ? tensor.to(device).to(dtype) : tensor;
}

// 参数整体迁移到 device 并转换成 dtype（undefined 的可选 bias 保持 undefined）。
void move_conv1d_to(Conv1dParams& conv, torch::Device device, torch::ScalarType dtype);
void move_conv_transpose1d_to(ConvTranspose1dParams& conv, torch::Device device,
                              torch::ScalarType dtype);
void move_linear_to(LinearParams& linear, torch::Device device, torch::ScalarType dtype);
void move_layer_norm_to(LayerNormParams& norm, torch::Device device, torch::ScalarType dtype);

/// 取必需权重；缺失 / 非 float32 时报错。
torch::Tensor require(const WeightMap& weights, std::string_view name);

bool has(const WeightMap& weights, std::string_view name);

/// 用 "<prefix>.weight"/"<prefix>.bias" 组装卷积参数。
Conv1dParams make_conv1d(const WeightMap& weights,
                         std::string_view prefix,
                         std::int64_t padding,
                         std::int64_t stride = 1,
                         std::int64_t dilation = 1,
                         std::int64_t groups = 1);

ConvTranspose1dParams make_conv_transpose1d(const WeightMap& weights,
                                            std::string_view prefix,
                                            std::int64_t padding,
                                            std::int64_t stride);

LinearParams make_linear(const WeightMap& weights, std::string_view prefix);

LayerNormParams make_layer_norm(const WeightMap& weights, std::string_view prefix);

// ---- ATen 前向封装（全部在调用方的 NoGradGuard 下执行）----
torch::Tensor conv1d_forward(const torch::Tensor& x, const Conv1dParams& conv);
torch::Tensor conv_transpose1d_forward(const torch::Tensor& x, const ConvTranspose1dParams& conv);
torch::Tensor linear_forward(const torch::Tensor& x, const LinearParams& params);
torch::Tensor embedding_forward(const torch::Tensor& weight, const torch::Tensor& indices);

/// 等价 infer/module/modules.py::LayerNorm.forward：[b, C, T] 上按 C 归一化。
///
/// dtype：直接用 ATen layer_norm 内核。fp16 输入在 CUDA 上内核内部以 fp32 累加统计量
/// （acc_type == float），与 Python 的 F.layer_norm(half) 行为一致，因此不需要手工 upcast
/// —— hand-written 的 LayerNorm 统计量在这里不存在 half 归约误差问题。
torch::Tensor layer_norm_forward(const torch::Tensor& x, const LayerNormParams& params, double eps = 1e-5);

/// commons.sequence_mask(lengths, max_length) → [b, max_length] 的 bool 张量。
torch::Tensor sequence_mask(const torch::Tensor& lengths, std::int64_t max_length);

/// 在 dim 维两侧补零（before/after 均需 >= 0）。
torch::Tensor pad_dim(const torch::Tensor& x, std::int64_t dim, std::int64_t before, std::int64_t after);

/// 在最后一维两侧补零。
torch::Tensor pad_last_dim(const torch::Tensor& x, std::int64_t before, std::int64_t after);

/// F.interpolate(..., mode="linear")（align_corners=False），用于实时路径的帧数对齐。
torch::Tensor interpolate_linear(const torch::Tensor& x, std::int64_t size);

/// F.interpolate(..., scale_factor=scale, mode="nearest")，只支持整数倍（SineGen 的 uv）。
torch::Tensor upsample_nearest(const torch::Tensor& x, std::int64_t scale);

/// 张量转 float32 / CPU / contiguous（load 阶段做一次，保证前向走同一条内核路径）。
torch::Tensor as_float_contiguous(const torch::Tensor& tensor);

}  // namespace rvc::models::detail::netg

// flow reverse：infer/module/models.py::ResidualCouplingBlock
//   4 × (ResidualCouplingLayer(mean_only=True) + Flip)，反向推理时按相反顺序执行；
//   ResidualCouplingLayer 内部的 WN 见 infer/module/modules.py::WN。

namespace rvc::models::detail::netg {

/// modules.py::WN（kernel_size=5, dilation_rate=1, n_layers=3, gin_channels=256）
struct WnParams {
    Conv1dParams cond_layer;  ///< [2*hidden*n_layers, gin, 1]
    std::vector<Conv1dParams> in_layers;
    std::vector<Conv1dParams> res_skip_layers;
    std::int64_t hidden_channels = 0;
};

/// modules.py::ResidualCouplingLayer（mean_only=True）
struct ResidualCouplingLayerParams {
    Conv1dParams pre;   ///< [hidden, half, 1]
    Conv1dParams post;  ///< [half, hidden, 1]
    WnParams wn;
    std::int64_t channels = 0;
    std::int64_t half_channels = 0;
};

class ResidualCouplingBlock {
 public:
    static ResidualCouplingBlock load(const WeightMap& weights, const SynthesizerConfig& config);
    std::string directml_graph() const;

    /// reverse=True 的前向（infer / 实时路径共用）。
    torch::Tensor reverse(const torch::Tensor& x,
                          const torch::Tensor& x_mask,
                          const std::optional<torch::Tensor>& g) const;

    /// 把 flow 的全部参数迁移到 device 并转换成 dtype（fp32/fp16）。
    void to(torch::Device device, torch::ScalarType dtype);

 private:
    std::vector<ResidualCouplingLayerParams> flows_;
};

/// modules.py::WN.forward
torch::Tensor wn_forward(const WnParams& params,
                         const torch::Tensor& x,
                         const torch::Tensor& x_mask,
                         const std::optional<torch::Tensor>& g);

}  // namespace rvc::models::detail::netg

// dec：infer/module/models.py::GeneratorNSF（if_f0=1）/ Generator（if_f0=0）
//   SineGen 谐波源（harmonic_num=0）→ noise_convs 注入 → [12,10,2,2] 转置卷积上采样
//   → 12 × ResBlock1 → conv_post / tanh。

namespace rvc::models::detail::netg {

/// modules.py::ResBlock1（resblock="1"）：3 组 (convs1[i], convs2[i])。
struct ResBlock1Params {
    std::array<Conv1dParams, 3> convs1;
    std::array<Conv1dParams, 3> convs2;
};

class Generator {
 public:
    static Generator load(const WeightMap& weights, const SynthesizerConfig& config);

    /// x: [b, inter_channels, T]；f0: [b, T]（NSF 必需）；g: [b, gin, 1]；
    /// source_noise: SineGen 的 randn_like 结果（[b, T*upp, 1]），未定义时内部随机；
    /// n_res: 实时路径的帧数对齐（return_length2）。
    torch::Tensor forward(const torch::Tensor& x,
                          const std::optional<torch::Tensor>& f0,
                          const std::optional<torch::Tensor>& g,
                          const torch::Tensor& source_noise,
                          std::optional<std::int64_t> n_res,
                          const dml::Decoder* decoder = nullptr) const;

    std::string decoder_graph() const;
    bool has_conditioning() const { return cond_.weight.defined(); }

    /// 把 dec 的全部参数迁移到 device 并转换成 dtype（fp32/fp16）。
    void to(torch::Device device, torch::ScalarType dtype);

    /// 当前参数 dtype（只读；load 后默认 float32）。
    torch::ScalarType dtype() const { return dtype_; }

 private:
    bool nsf_ = true;
    std::int64_t num_kernels_ = 0;
    std::int64_t num_upsamples_ = 0;
    std::int64_t upp_ = 1;
    std::int64_t sampling_rate_ = 0;
    Conv1dParams conv_pre_;
    Conv1dParams cond_;
    std::vector<ConvTranspose1dParams> ups_;
    std::vector<Conv1dParams> noise_convs_;
    std::vector<ResBlock1Params> resblocks_;
    Conv1dParams conv_post_;
    LinearParams l_linear_;
    /// 参数 dtype；SineGen 的相位/窗计算保持 float32（精度敏感），输出再 cast 回来。
    torch::ScalarType dtype_ = torch::kFloat32;
};

}  // namespace rvc::models::detail::netg

// enc_p：infer/module/models.py::TextEncoder
//   phone/pitch embedding → sqrt(hidden) → LeakyReLU → 6 层 relative-window
//   self-attention Encoder（attentions.py::Encoder）→ Conv1d proj → (m, logs)。

namespace rvc::models::detail::netg {

/// attentions.py::MultiHeadAttention（heads_share=True, block_length=None,
/// proximal_bias=False）。
struct MultiHeadAttentionParams {
    Conv1dParams conv_q;
    Conv1dParams conv_k;
    Conv1dParams conv_v;
    Conv1dParams conv_o;
    torch::Tensor emb_rel_k;  ///< [1, 2*window+1, k_channels]
    torch::Tensor emb_rel_v;  ///< [1, 2*window+1, k_channels]
    std::int64_t n_heads = 0;
    std::int64_t k_channels = 0;
};

/// attentions.py::FFN（activation=None → ReLU，kernel_size=3，非 causal）。
struct FfnParams {
    Conv1dParams conv_1;
    Conv1dParams conv_2;
    std::int64_t kernel_size = 1;
};

struct EncoderLayerParams {
    MultiHeadAttentionParams attention;
    LayerNormParams norm_1;
    LayerNormParams norm_2;
    FfnParams ffn;
};

/// enc_p 的完整前向。pitch 为 std::nullopt 时对应 TextEncoder(f0=False)（nono 模型）。
class TextEncoder {
 public:
    static TextEncoder load(const WeightMap& weights, const SynthesizerConfig& config);
    std::string directml_graph() const;
    std::int64_t relative_window() const { return (layers_.front().attention.emb_rel_k.size(1) - 1) / 2; }
    std::int64_t attention_heads() const { return layers_.front().attention.n_heads; }

    struct Output {
        torch::Tensor m;       ///< [b, inter_channels, T']
        torch::Tensor logs;    ///< [b, inter_channels, T']
        torch::Tensor x_mask;  ///< [b, 1, T']
    };

    Output forward(const torch::Tensor& phone,
                   const std::optional<torch::Tensor>& pitch,
                   const torch::Tensor& lengths,
                   std::optional<std::int64_t> skip_head, const dml::Network* network = nullptr) const;

    /// 把 enc_p 的全部参数迁移到 device 并转换成 dtype（fp32/fp16）。
    void to(torch::Device device, torch::ScalarType dtype);

 private:
    LinearParams emb_phone_;
    std::optional<torch::Tensor> emb_pitch_;
    std::vector<EncoderLayerParams> layers_;
    Conv1dParams proj_;
    std::int64_t hidden_channels_ = 0;
    std::int64_t out_channels_ = 0;
};

/// 单层 relative-window self-attention（x 同时作为 query/key/value 的输入）。
torch::Tensor multi_head_attention_forward(const MultiHeadAttentionParams& params,
                                           const torch::Tensor& x,
                                           const torch::Tensor& attn_mask);

}  // namespace rvc::models::detail::netg

}
