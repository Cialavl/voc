module;
#include <torch/torch.h>
#include <torch/types.h>

#include <cmath>

module rvc.models.detail.netg;
import std;

extern "C++" {
namespace rvc::models::detail::netg {
namespace {

constexpr double kLreluSlope = 0.1;
constexpr double kMaskFill = -1e4;

/// attentions.py::MultiHeadAttention._get_relative_embeddings
torch::Tensor get_relative_embeddings(const torch::Tensor& relative_embeddings, int64_t length) {
    const int64_t window_size = (relative_embeddings.size(1) - 1) / 2;
    const int64_t pad_length = std::max<int64_t>(length - (window_size + 1), 0);
    const int64_t slice_start = std::max<int64_t>((window_size + 1) - length, 0);
    const int64_t slice_end = slice_start + 2 * length - 1;
    torch::Tensor padded = relative_embeddings;
    if (pad_length > 0) {
        padded = pad_dim(relative_embeddings, 1, pad_length, pad_length);
    }
    return padded.slice(1, slice_start, slice_end);
}

/// attentions.py::MultiHeadAttention._relative_position_to_absolute_position
/// x: [b, h, l, 2*l-1] → [b, h, l, l]
torch::Tensor relative_position_to_absolute_position(const torch::Tensor& x) {
    const int64_t batch = x.size(0);
    const int64_t heads = x.size(1);
    const int64_t length = x.size(2);
    auto padded = pad_last_dim(x, 0, 1);                             // [b, h, l, 2*l]
    auto flat = padded.reshape({batch, heads, length * 2 * length}); // 与 Python 的 view 一致
    auto flat_padded = pad_last_dim(flat, 0, length - 1);
    auto reshaped = flat_padded.reshape({batch, heads, length + 1, 2 * length - 1});
    return reshaped.slice(2, 0, length).slice(3, length - 1);
}

/// attentions.py::MultiHeadAttention._absolute_position_to_relative_position
/// x: [b, h, l, l] → [b, h, l, 2*l-1]
torch::Tensor absolute_position_to_relative_position(const torch::Tensor& x) {
    const int64_t batch = x.size(0);
    const int64_t heads = x.size(1);
    const int64_t length = x.size(2);
    auto padded = pad_last_dim(x, 0, length - 1);  // [b, h, l, 2*l-1]
    auto flat = padded.reshape({batch, heads, length * length + length * (length - 1)});
    auto flat_padded = pad_last_dim(flat, length, 0);
    auto reshaped = flat_padded.reshape({batch, heads, length, 2 * length});
    return reshaped.slice(3, 1);
}

/// attentions.py::FFN.forward（_same_padding + ReLU 激活）
torch::Tensor ffn_forward(const FfnParams& params, const torch::Tensor& x, const torch::Tensor& x_mask) {
    auto inner = x * x_mask;
    if (params.kernel_size != 1) {
        const int64_t pad_left = (params.kernel_size - 1) / 2;
        const int64_t pad_right = params.kernel_size / 2;
        inner = pad_dim(inner, 2, pad_left, pad_right);
    }
    inner = conv1d_forward(inner, params.conv_1);
    inner = torch::relu(inner);
    // Python 的 padding() 内部总是先 x * x_mask（第二次调用同样如此），
    // 即无效帧在 conv_2 之前被清零；否则 padding 后 conv_1 的泄漏值会参与 conv_2。
    inner = inner * x_mask;
    if (params.kernel_size != 1) {
        const int64_t pad_left = (params.kernel_size - 1) / 2;
        const int64_t pad_right = params.kernel_size / 2;
        inner = pad_dim(inner, 2, pad_left, pad_right);
    }
    inner = conv1d_forward(inner, params.conv_2);
    return inner * x_mask;
}

/// attentions.py::Encoder.forward
torch::Tensor encoder_forward(const std::vector<EncoderLayerParams>& layers,
                              torch::Tensor x,
                              const torch::Tensor& x_mask) {
    auto attn_mask = x_mask.unsqueeze(2) * x_mask.unsqueeze(-1);  // [b, 1, T, T]
    x = x * x_mask;
    for (const auto& layer : layers) {
        auto y = multi_head_attention_forward(layer.attention, x, attn_mask);
        x = layer_norm_forward(x + y, layer.norm_1);
        y = ffn_forward(layer.ffn, x, x_mask);
        x = layer_norm_forward(x + y, layer.norm_2);
    }
    return x * x_mask;
}

}  // namespace

TextEncoder TextEncoder::load(const WeightMap& weights, const SynthesizerConfig& config) {
    TextEncoder encoder;
    encoder.hidden_channels_ = config.hidden_channels;
    encoder.out_channels_ = config.inter_channels;
    encoder.emb_phone_ = make_linear(weights, "enc_p.emb_phone");
    if (config.if_f0 != 0) {
        encoder.emb_pitch_ = require(weights, "enc_p.emb_pitch.weight");
    }

    const int64_t n_layers = config.n_layers;
    encoder.layers_.reserve(static_cast<size_t>(n_layers));
    for (int64_t index = 0; index < n_layers; ++index) {
        const std::string attn_prefix = "enc_p.encoder.attn_layers." + std::to_string(index);
        EncoderLayerParams layer;
        layer.attention.conv_q = make_conv1d(weights, attn_prefix + ".conv_q", 0);
        layer.attention.conv_k = make_conv1d(weights, attn_prefix + ".conv_k", 0);
        layer.attention.conv_v = make_conv1d(weights, attn_prefix + ".conv_v", 0);
        layer.attention.conv_o = make_conv1d(weights, attn_prefix + ".conv_o", 0);
        layer.attention.emb_rel_k = require(weights, attn_prefix + ".emb_rel_k");
        layer.attention.emb_rel_v = require(weights, attn_prefix + ".emb_rel_v");
        layer.attention.n_heads = config.n_heads;
        if (config.n_heads <= 0 || config.hidden_channels % config.n_heads != 0) {
            fail("hidden_channels must be divisible by n_heads");
        }
        layer.attention.k_channels = config.hidden_channels / config.n_heads;
        const std::string encoder_prefix = "enc_p.encoder.";
        layer.norm_1 = make_layer_norm(weights, encoder_prefix + "norm_layers_1." + std::to_string(index));
        layer.norm_2 = make_layer_norm(weights, encoder_prefix + "norm_layers_2." + std::to_string(index));
        const std::string ffn_prefix = encoder_prefix + "ffn_layers." + std::to_string(index);
        layer.ffn.conv_1 = make_conv1d(weights, ffn_prefix + ".conv_1", 0);
        layer.ffn.conv_2 = make_conv1d(weights, ffn_prefix + ".conv_2", 0);
        layer.ffn.kernel_size = layer.ffn.conv_1.kernel_size();
        if (layer.ffn.conv_2.kernel_size() != layer.ffn.kernel_size) {
            fail("FFN conv_1/conv_2 kernel sizes differ");
        }
        encoder.layers_.push_back(std::move(layer));
    }
    encoder.proj_ = make_conv1d(weights, "enc_p.proj", 0);
    return encoder;
}

TextEncoder::Output TextEncoder::forward(const torch::Tensor& phone,
                                         const std::optional<torch::Tensor>& pitch,
                                         const torch::Tensor& lengths,
                                         std::optional<int64_t> skip_head, const dml::Network* network) const {
    if (network) {
        const auto n = phone.size(1);
        if (n <= 0) fail("empty DirectML encoder input");
        const auto heads = attention_heads(), window = relative_window();
        auto mask = sequence_mask(lengths, n).unsqueeze(1).to(torch::kFloat32);
        std::vector<torch::Tensor> feeds{phone, mask};
        if (emb_pitch_) feeds.push_back(pitch.value());
        auto indices = torch::arange(1 - n, n, torch::kLong) + window;
        feeds.push_back(torch::where((indices >= 0) & (indices <= 2 * window), indices, 2 * window + 1));
        auto append = [&](std::initializer_list<int64_t> values) {
            feeds.push_back(torch::tensor(std::vector<int64_t>(values), torch::kInt64));
        };
        append({0,0,0,0,0,n-1});           // relative logits -> absolute logits
        append({1,heads,n+1,2*n-1});
        append({0,n-1});
        append({n,INT64_MAX});
        append({0,0,0,0,0,0,0,n-1});       // absolute weights -> relative weights
        append({0,0,n,0,0,0});
        append({1,heads,n,2*n});
        auto stats = (*network)(feeds);
        if (skip_head) {
            stats = stats.slice(2, *skip_head);
            mask = mask.slice(2, *skip_head);
        }
        return {stats.slice(1,0,out_channels_), stats.slice(1,out_channels_), mask};
    }
    auto x = linear_forward(phone, emb_phone_);
    if (pitch.has_value()) {
        if (!emb_pitch_.has_value()) {
            fail("pitch embedding is not available for this model");
        }
        x = x + embedding_forward(*emb_pitch_, *pitch);
    }
    x = x * static_cast<float>(std::sqrt(static_cast<double>(hidden_channels_)));
    x = torch::leaky_relu(x, kLreluSlope);
    x = x.transpose(1, 2);  // [b, h, t]

    const int64_t length = x.size(2);
    auto x_mask = sequence_mask(lengths, length).unsqueeze(1).to(x.dtype());
    x = encoder_forward(layers_, x * x_mask, x_mask);
    if (skip_head.has_value()) {
        x = x.slice(2, *skip_head);
        x_mask = x_mask.slice(2, *skip_head);
    }
    auto stats = conv1d_forward(x, proj_) * x_mask;
    return Output{stats.slice(1, 0, out_channels_), stats.slice(1, out_channels_, 2 * out_channels_),
                  x_mask};
}

void TextEncoder::to(torch::Device device, torch::ScalarType dtype) {
    move_linear_to(emb_phone_, device, dtype);
    if (emb_pitch_.has_value()) {
        emb_pitch_ = move_tensor(*emb_pitch_, device, dtype);
    }
    for (auto& layer : layers_) {
        move_conv1d_to(layer.attention.conv_q, device, dtype);
        move_conv1d_to(layer.attention.conv_k, device, dtype);
        move_conv1d_to(layer.attention.conv_v, device, dtype);
        move_conv1d_to(layer.attention.conv_o, device, dtype);
        layer.attention.emb_rel_k = move_tensor(layer.attention.emb_rel_k, device, dtype);
        layer.attention.emb_rel_v = move_tensor(layer.attention.emb_rel_v, device, dtype);
        move_layer_norm_to(layer.norm_1, device, dtype);
        move_layer_norm_to(layer.norm_2, device, dtype);
        move_conv1d_to(layer.ffn.conv_1, device, dtype);
        move_conv1d_to(layer.ffn.conv_2, device, dtype);
    }
    move_conv1d_to(proj_, device, dtype);
}

torch::Tensor multi_head_attention_forward(const MultiHeadAttentionParams& params,
                                           const torch::Tensor& x,
                                           const torch::Tensor& attn_mask) {
    auto query = conv1d_forward(x, params.conv_q);
    auto key = conv1d_forward(x, params.conv_k);
    auto value = conv1d_forward(x, params.conv_v);

    const int64_t batch = key.size(0);
    const int64_t channels = key.size(1);
    const int64_t t_s = key.size(2);
    const int64_t t_t = query.size(2);

    // [b, d, t] -> [b, n_h, t, d_k]
    auto query_r = query.view({batch, params.n_heads, params.k_channels, t_t}).transpose(2, 3);
    auto key_r = key.view({batch, params.n_heads, params.k_channels, t_s}).transpose(2, 3);
    auto value_r = value.view({batch, params.n_heads, params.k_channels, t_s}).transpose(2, 3);

    const auto scale = static_cast<float>(std::sqrt(static_cast<double>(params.k_channels)));
    auto query_scaled = query_r / scale;
    auto scores = torch::matmul(query_scaled, key_r.transpose(-2, -1));

    // relative-window attention（heads_share=True）
    auto key_relative = get_relative_embeddings(params.emb_rel_k, t_s);
    auto rel_logits = torch::matmul(query_scaled, key_relative.unsqueeze(0).transpose(-2, -1));
    scores = scores + relative_position_to_absolute_position(rel_logits);

    scores = scores.masked_fill(attn_mask.eq(0), kMaskFill);
    auto p_attn = torch::softmax(scores, -1);

    auto output = torch::matmul(p_attn, value_r);
    auto relative_weights = absolute_position_to_relative_position(p_attn);
    auto value_relative = get_relative_embeddings(params.emb_rel_v, t_s);
    output = output + torch::matmul(relative_weights, value_relative.unsqueeze(0));

    output = output.transpose(2, 3).contiguous().view({batch, channels, t_t});
    return conv1d_forward(output, params.conv_o);
}

}  // namespace rvc::models::detail::netg
} // extern "C++"
