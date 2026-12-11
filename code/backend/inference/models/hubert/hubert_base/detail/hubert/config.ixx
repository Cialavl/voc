export module voc.models.hubert.hubert_base.detail.hubert.config;
import std;

export extern "C++" {

// HuBERT 结构参数（assets/hubert_base/config.json，对应 transformers 4.49 HubertConfig）。
//
// 只保留 HubertModel.forward 推理路径需要的字段：dropout / LayerDrop / SpecAugment /
// CTC 头等在 eval 推理中不起作用（或本实现不支持），不进入结构参数。

namespace rvc::models::detail::hubert {

struct HubertConfig {
    // ---- feature extractor（HubertFeatureEncoder）----
    std::vector<std::int64_t> conv_dim;
    std::vector<std::int64_t> conv_kernel;
    std::vector<std::int64_t> conv_stride;
    std::int64_t num_feat_extract_layers = 0;
    /// "group"（第 0 层 GroupNorm，其余无 norm）或 "layer"（每层 LayerNorm）。
    std::string feat_extract_norm = "group";
    std::string feat_extract_activation = "gelu";
    bool conv_bias = false;

    // ---- feature projection（HubertFeatureProjection）----
    bool feat_proj_layer_norm = true;
    std::int64_t hidden_size = 768;

    // ---- positional conv（HubertPositionalConvEmbedding）----
    std::int64_t num_conv_pos_embeddings = 128;
    std::int64_t num_conv_pos_embedding_groups = 16;
    bool conv_pos_batch_norm = false;

    // ---- Transformer encoder（HubertEncoder，post-norm）----
    std::int64_t num_hidden_layers = 12;
    std::int64_t num_attention_heads = 12;
    std::int64_t intermediate_size = 3072;
    std::string hidden_act = "gelu";
    double layer_norm_eps = 1e-5;
    bool do_stable_layer_norm = false;

    // ---- HubertModelWithFinalProj（RVC v1 特征）----
    std::int64_t classifier_proj_size = 256;

    /// 每个注意力头的维度（hidden_size / num_attention_heads）。
    std::int64_t head_dim() const { return hidden_size / num_attention_heads; }
    /// 注意力缩放 1 / sqrt(head_dim)，解析时算好避免重复开方。
    double attention_scale = 0.0;
};

/// 读取并校验 config.json；字段缺失时使用 HF 默认值，结构不一致或本实现不支持的
/// 配置（do_stable_layer_norm / conv_pos_batch_norm / 非 gelu 激活等）返回错误。
std::expected<HubertConfig, std::string> parse_hubert_config(const std::filesystem::path& path);

}  // namespace rvc::models::detail::hubert

}
