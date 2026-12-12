module;
#include <torch/torch.h>
#include <torch/types.h>

#include "net_graph.pb.h"

#include <cmath>

module rvc.models.dml.native_graph;
import std;
import rvc.models.detail.netg;

extern "C++" {
namespace rvc::models::detail::netg {
using dml::NetGraph;

std::string Generator::decoder_graph() const {
    NetGraph graph;
    graph.input("latent", conv_pre_.in_channels(), "frames");
    auto x = graph.conv("pre", "latent", conv_pre_);
    if (cond_.weight.defined()) {
        graph.input("speaker", cond_.in_channels(), nullptr);
        x = graph.add("Add", "conditioned", {x, graph.conv("cond", "speaker", cond_)}).output(0);
    }
    if (nsf_) graph.input("source", 1, "samples");
    const auto divisor = graph.weight("kernel_count", torch::tensor(static_cast<float>(num_kernels_)));
    for (int64_t i = 0; i < num_upsamples_; ++i) {
        const auto stage = "stage" + std::to_string(i);
        x = graph.up(stage + ".up", graph.activation(x, 0.1f), ups_[i]);
        if (nsf_) {
            auto noise = graph.conv(stage + ".noise", "source", noise_convs_[i]);
            x = graph.add("Add", stage + ".nsf", {x, noise}).output(0);
        }
        std::string sum;
        const auto activated = graph.activation(x, 0.1f);
        for (int64_t j = 0; j < num_kernels_; ++j) {
            const auto prefix = stage + ".block" + std::to_string(j);
            const auto& block = resblocks_[i * num_kernels_ + j];
            auto branch = x;
            for (size_t k = 0; k < block.convs1.size(); ++k) {
                const auto layer = prefix + "." + std::to_string(k);
                auto y = graph.conv(layer + ".first", k ? graph.activation(branch, 0.1f) : activated, block.convs1[k]);
                y = graph.conv(layer + ".second", graph.activation(y, 0.1f), block.convs2[k]);
                branch = graph.add("Add", layer + ".residual", {y, branch}).output(0);
            }
            sum = j ? graph.add("Add", prefix + ".sum", {sum, branch}).output(0) : branch;
        }
        x = graph.add("Div", stage + ".average", {sum, divisor}).output(0);
    }
    return graph.finish(graph.conv("post", graph.activation(x, 0.01f), conv_post_));
}

std::string ResidualCouplingBlock::directml_graph() const {
    NetGraph graph("rvc_reverse_flow");
    const auto channels = flows_.front().channels;
    graph.input("z", channels, "frames");
    graph.input("mask", 1, "frames");
    graph.input("speaker", flows_.front().wn.cond_layer.in_channels(), nullptr);
    const auto reversed_channels = graph.weight("reversed_channels", torch::arange(channels - 1, -1, -1, torch::kLong));
    std::string z = "z";
    auto masked = [&](const std::string& x) { return graph.op("Mul", {x, "mask"}); };
    for (size_t f = flows_.size(); f-- > 0;) {
        const auto& layer = flows_[f];
        auto prefix = "flow" + std::to_string(f);
        z = graph.axis_op("Gather", {z, reversed_channels}, 1);
        auto left = graph.channels(z, 0, layer.half_channels);
        auto right = graph.channels(z, layer.half_channels, channels);
        auto h = masked(graph.conv(prefix + ".pre", left, layer.pre));
        const auto& wn = layer.wn;
        const auto width = wn.hidden_channels;
        auto speaker = graph.conv(prefix + ".cond", "speaker", wn.cond_layer);
        std::string sum;
        for (size_t i = 0; i < wn.in_layers.size(); ++i) {
            auto label = prefix + "." + std::to_string(i);
            auto a = graph.conv(label + ".in", h, wn.in_layers[i]);
            auto g = graph.channels(speaker, i * 2 * width, (i + 1) * 2 * width);
            a = graph.op("Add", {a, g});
            auto gate = graph.op("Mul", {graph.op("Tanh", {graph.channels(a, 0, width)}),
                                         graph.op("Sigmoid", {graph.channels(a, width, 2 * width)})});
            auto skip = graph.conv(label + ".out", gate, wn.res_skip_layers[i]);
            if (i + 1 < wn.in_layers.size()) {
                h = masked(graph.op("Add", {h, graph.channels(skip, 0, width)}));
                skip = graph.channels(skip, width, width * 2);
            }
            sum = sum.empty() ? skip : graph.op("Add", {sum, skip});
        }
        const auto stats = masked(graph.conv(prefix + ".post", masked(sum), layer.post));
        z = graph.axis_op("Concat", {left, masked(graph.op("Sub", {right, stats}))}, 1);
    }
    return graph.output(z, channels);
}

std::string TextEncoder::directml_graph() const {
    NetGraph graph("rvc_text_encoder");
    graph.shaped_input("phone", 1, {1, -1, emb_phone_.weight.size(1)});
    graph.input("mask", 1, "frames");
    if (emb_pitch_) graph.shaped_input("pitch", 7, {1, -1});
    graph.shaped_input("rel_ids", 7, {-1});
    // Shape and padding inputs are small vectors derived from the actual frame
    // count. All six attention layers share them, including sub-window inputs.
    for (auto [name, n] : {std::pair{"key_pad", 6}, {"key_shape", 4}, {"key_start", 2},
                           {"key_end", 2}, {"attn_pad", 8}, {"value_pad", 6}, {"value_shape", 4}})
        graph.shaped_input(name, 7, {n});
    auto weight = [&](std::string n, const torch::Tensor& t) { return graph.weight(std::move(n), t); };
    auto masked = [&](const std::string& x) { return graph.op("Mul", {x, "mask"}); };
    auto x = graph.op("MatMul", {"phone", weight("phone_w", emb_phone_.weight.t())});
    if (emb_phone_.bias.defined()) x = graph.op("Add", {x, weight("phone_b", emb_phone_.bias)});
    if (emb_pitch_) x = graph.op("Add", {x, graph.axis_op("Gather", {weight("pitch_w", *emb_pitch_), "pitch"}, 0)});
    const auto scale = weight("emb_scale", torch::tensor(static_cast<float>(std::sqrt(hidden_channels_))));
    x = masked(graph.transpose(graph.activation(graph.op("Mul", {x, scale}), 0.1f), {0, 2, 1}));
    x = masked(x);
    const auto mask4 = graph.op("Unsqueeze", {"mask", graph.ints({2})});
    const auto mask = graph.op("Greater", {graph.op("Mul", {mask4, graph.transpose(mask4, {0,1,3,2})}),
                                           weight("zero", torch::tensor(0.0f))});
    const auto fill = weight("masked_score", torch::tensor(-10000.0f));
    const int64_t heads = attention_heads(), width = layers_.front().attention.k_channels;
    auto head_shape = graph.ints({1, heads, width, -1});
    auto flat_shape = graph.ints({1, heads, -1});
    auto padded_key = graph.ints({0,0,0,0,0,0,0,1});
    auto axes = graph.ints({2,3});
    auto qscale = weight("q_scale", torch::tensor(static_cast<float>(std::sqrt(width))));
    auto split_heads = [&](const std::string& t) {
        return graph.transpose(graph.op("Reshape", {t, head_shape}), {0,1,3,2});
    };
    auto relative = [&](const std::string& key, const torch::Tensor& table) {
        const auto extra = torch::zeros({1, 1, table.size(2)}, table.options());
        return graph.axis_op("Gather", {weight(key, torch::cat({table, extra}, 1)), "rel_ids"}, 1);
    };
    auto normalize = [&](const std::string& value, const LayerNormParams& p, const std::string& label) {
        auto y = graph.op("LayerNormalization", {graph.transpose(value, {0,2,1}), weight(label+".w", p.gamma),
                                                weight(label+".b", p.beta)});
        return graph.transpose(y, {0,2,1});
    };
    for (size_t i = 0; i < layers_.size(); ++i) {
        const auto& l = layers_[i];
        const auto& a = l.attention;
        const auto prefix = "enc" + std::to_string(i);
        auto q = graph.op("Div", {split_heads(graph.conv(prefix+".q", x, a.conv_q)), qscale});
        auto k = split_heads(graph.conv(prefix+".k", x, a.conv_k));
        auto v = split_heads(graph.conv(prefix+".v", x, a.conv_v));
        auto scores = graph.op("MatMul", {q, graph.transpose(k, {0,1,3,2})});
        auto logits = graph.op("MatMul", {q, graph.transpose(relative(prefix+".rel_k", a.emb_rel_k), {0,2,1})});
        logits = graph.op("Reshape", {graph.op("Pad", {logits, padded_key}), flat_shape});
        logits = graph.op("Reshape", {graph.op("Pad", {logits, "key_pad"}), "key_shape"});
        logits = graph.op("Slice", {logits, "key_start", "key_end", axes});
        auto attn = graph.axis_op("Softmax", {graph.op("Where", {mask, graph.op("Add", {scores, logits}), fill})}, -1);
        auto values = graph.op("MatMul", {attn, v});
        auto rel = graph.op("Reshape", {graph.op("Pad", {attn, "attn_pad"}), flat_shape});
        rel = graph.op("Reshape", {graph.op("Pad", {rel, "value_pad"}), "value_shape"});
        rel = graph.op("Slice", {rel, graph.ints({1}), graph.ints({INT64_MAX}), graph.ints({3})});
        values = graph.op("Add", {values, graph.op("MatMul", {rel, relative(prefix+".rel_v", a.emb_rel_v)})});
        auto merged = graph.op("Reshape", {graph.transpose(values, {0,1,3,2}), graph.ints({1,hidden_channels_,-1})});
        x = normalize(graph.op("Add", {x,graph.conv(prefix+".o", merged, a.conv_o)}), l.norm_1, prefix+".n1");
        const auto padding = graph.ints({0,0,(l.ffn.kernel_size-1)/2,0,0,l.ffn.kernel_size/2});
        auto y = graph.conv(prefix+".ff1", graph.op("Pad", {masked(x), padding}), l.ffn.conv_1);
        y = graph.conv(prefix+".ff2", graph.op("Pad", {masked(graph.op("Relu", {y})), padding}), l.ffn.conv_2);
        x = normalize(graph.op("Add", {x, masked(y)}), l.norm_2, prefix+".n2");
    }
    return graph.output(masked(graph.conv("projection", masked(x), proj_)), 2 * out_channels_);
}
}
} // extern "C++"
