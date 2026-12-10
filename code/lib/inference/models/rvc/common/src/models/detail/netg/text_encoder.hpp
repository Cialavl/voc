#pragma once

// enc_p：infer/module/models.py::TextEncoder
//   phone/pitch embedding → sqrt(hidden) → LeakyReLU → 6 层 relative-window
//   self-attention Encoder（attentions.py::Encoder）→ Conv1d proj → (m, logs)。

#include "common.hpp"
#include "rvc/models/dml/decoder.hpp"
#include "rvc/models/synthesizer_config.hpp"

#include <optional>
#include <vector>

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
    int64_t n_heads = 0;
    int64_t k_channels = 0;
};

/// attentions.py::FFN（activation=None → ReLU，kernel_size=3，非 causal）。
struct FfnParams {
    Conv1dParams conv_1;
    Conv1dParams conv_2;
    int64_t kernel_size = 1;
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
    int64_t relative_window() const { return (layers_.front().attention.emb_rel_k.size(1) - 1) / 2; }
    int64_t attention_heads() const { return layers_.front().attention.n_heads; }

    struct Output {
        torch::Tensor m;       ///< [b, inter_channels, T']
        torch::Tensor logs;    ///< [b, inter_channels, T']
        torch::Tensor x_mask;  ///< [b, 1, T']
    };

    Output forward(const torch::Tensor& phone,
                   const std::optional<torch::Tensor>& pitch,
                   const torch::Tensor& lengths,
                   std::optional<int64_t> skip_head, const dml::Network* network = nullptr) const;

    /// 把 enc_p 的全部参数迁移到 device 并转换成 dtype（fp32/fp16）。
    void to(torch::Device device, torch::ScalarType dtype);

 private:
    LinearParams emb_phone_;
    std::optional<torch::Tensor> emb_pitch_;
    std::vector<EncoderLayerParams> layers_;
    Conv1dParams proj_;
    int64_t hidden_channels_ = 0;
    int64_t out_channels_ = 0;
};

/// 单层 relative-window self-attention（x 同时作为 query/key/value 的输入）。
torch::Tensor multi_head_attention_forward(const MultiHeadAttentionParams& params,
                                           const torch::Tensor& x,
                                           const torch::Tensor& attn_mask);

}  // namespace rvc::models::detail::netg
