module;
#include <torch/types.h>

export module voc.models.hubert.hubert_base.detail.hubert.weights;
import std;
export import rvc.io;
export import voc.models.hubert.hubert_base.detail.hubert.config;

export extern "C++" {

// HuBERT state_dict 的加载、weight_norm 折叠与形状校验。
//
// 权重来自 assets/hubert_base/pytorch_model.bin（裸 state_dict，213 个 fp16 张量）：
//   feature_extractor.conv_layers.{i}.conv.weight / .layer_norm.{weight,bias}
//   feature_projection.projection.{weight,bias} / feature_projection.layer_norm.{weight,bias}
//   encoder.pos_conv_embed.conv.bias / encoder.pos_conv_embed.conv.parametrizations.weight.original{0,1}
//   encoder.layer_norm.{weight,bias}
//   encoder.layers.{i}.attention.{k_proj,v_proj,q_proj,out_proj}.{weight,bias}
//   encoder.layers.{i}.feed_forward.{intermediate_dense,output_dense}.{weight,bias}
//   encoder.layers.{i}.{layer_norm,final_layer_norm}.{weight,bias}
//   final_proj.{weight,bias}
// 训练期 SpecAugment 的 masked_spec_embed 在 eval 推理中不参与计算，加载时显式忽略。
//
// positional conv 的 weight_norm（dim=2，不是默认 dim=0）在这里折叠成普通权重：
// 先把它换成共享 fold_weight_norm_prefix 认识的 weight_g/weight_v 名字，
// 再交给 rvc::models::fold_weight_norm_prefix(weights, "encoder.pos_conv_embed.conv.", 2)。
//
// 所有张量统一转成 CPU fp32 连续内存（checkpoint 里是 fp16，与 HF
// from_pretrained(torch_dtype=float32) 的 fp16→fp32 精确加宽一致）。

namespace rvc::models::detail::hubert {

/// feature_extractor 的一层 conv（第 0 层还带 GroupNorm/LayerNorm 仿射参数）。
struct ConvLayerWeights {
    torch::Tensor conv_weight;                 // [out_dim, in_dim, kernel]
    std::optional<torch::Tensor> conv_bias;    // config.conv_bias=true 时存在
    std::optional<torch::Tensor> norm_weight;  // feat_extract_norm 对应 norm 的仿射参数
    std::optional<torch::Tensor> norm_bias;
};

/// post-norm Transformer 单层（HubertEncoderLayer）。
struct EncoderLayerWeights {
    torch::Tensor q_weight;
    torch::Tensor q_bias;
    torch::Tensor k_weight;
    torch::Tensor k_bias;
    torch::Tensor v_weight;
    torch::Tensor v_bias;
    torch::Tensor out_weight;
    torch::Tensor out_bias;
    torch::Tensor ff_intermediate_weight;  // [intermediate_size, hidden_size]
    torch::Tensor ff_intermediate_bias;
    torch::Tensor ff_output_weight;        // [hidden_size, intermediate_size]
    torch::Tensor ff_output_bias;
    torch::Tensor layer_norm_weight;
    torch::Tensor layer_norm_bias;
    torch::Tensor final_layer_norm_weight;
    torch::Tensor final_layer_norm_bias;
};

struct HubertWeights {
    std::vector<ConvLayerWeights> conv_layers;

    std::optional<torch::Tensor> feature_projection_layer_norm_weight;
    std::optional<torch::Tensor> feature_projection_layer_norm_bias;
    torch::Tensor feature_projection_weight;
    torch::Tensor feature_projection_bias;

    /// positional conv：weight_norm 已按 dim=2 折叠成普通 conv 权重。
    torch::Tensor positional_conv_weight;  // [hidden, hidden/groups, kernel]
    torch::Tensor positional_conv_weight_g;
    torch::Tensor positional_conv_weight_v;
    std::optional<torch::Tensor> positional_conv_bias;

    torch::Tensor encoder_layer_norm_weight;
    torch::Tensor encoder_layer_norm_bias;

    std::vector<EncoderLayerWeights> layers;

    /// HubertModelWithFinalProj 的 final_proj（RVC v1 特征）。
    torch::Tensor final_proj_weight;  // [classifier_proj_size, hidden]
    torch::Tensor final_proj_bias;

    /// 把全部参数（含 optional 的 bias/norm）迁移到 device 并统一转换为 dtype。
    /// 数值只在 fp32→fp16 转换时发生舍入；同一 (device, dtype) 重复调用是 no-op。
    void to(torch::Device device, torch::ScalarType dtype);
};

/// 从 checkpoint 提取并校验全部权重。
///
/// checkpoint 可以是裸 state_dict（io::load_checkpoint 会把它放在 metadata 里），
/// 也可以是 {"weight": state_dict} 形式的检查点。缺少张量、形状不符、
/// 出现未预期张量（masked_spec_embed 除外）都会返回错误而不是静默跳过。
std::expected<HubertWeights, std::string> load_hubert_weights(const io::Checkpoint& checkpoint,
                                                              const HubertConfig& config);

}  // namespace rvc::models::detail::hubert

}
