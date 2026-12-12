// Model graph adapted from FunASR runtime/llama.cpp (Apache-2.0).
module;
#include <ggml.h>
#include <gguf.h>

module voc.models.funasr.fun_asr_nano;
import std;
import voc.models.funasr.common.gguf_files;
import voc.inference.backends.ggml.cpu_graph;
import voc.inference.backends.llama_cpp.session;
import voc.models.funasr.common.features;
import voc.models.fsmn_vad;

namespace voc::funasr {
using ggml::graph_context;
using ggml::layer_norm;
using ggml::linear;
using ggml::run_graph;
using ggml::Execution;
using ggml::Weights;
using fsmn_vad::Segments;
namespace {
using namespace std;
struct EncoderConfig {
    int d_model = 512, n_head = 4, num_blocks = 50, tp_blocks = 20, kernel = 11, adp_llm = 1024,
        adp_layers = 2, adp_head = 8;
};

struct EncoderWeights : Weights {
    using Weights::Weights;
    EncoderConfig c;
};
static ggml_tensor *sanm_attention(ggml_context *c, EncoderWeights &m, const std::string &p, ggml_tensor *x,
                                   int T) {
    const int D = m.c.d_model, H = m.c.n_head, dk = D / H, K = m.c.kernel;
    ggml_tensor *qkv = linear(c, m.g(p + "linear_q_k_v.weight"), m.g(p + "linear_q_k_v.bias"), x);
    size_t nb1 = qkv->nb[1];
    ggml_tensor *q = ggml_cont(c, ggml_view_2d(c, qkv, D, T, nb1, 0));
    ggml_tensor *k = ggml_cont(c, ggml_view_2d(c, qkv, D, T, nb1, (size_t)D * sizeof(float)));
    ggml_tensor *v = ggml_cont(c, ggml_view_2d(c, qkv, D, T, nb1, (size_t)2 * D * sizeof(float)));
    const int pad = (K - 1) / 2;
    ggml_tensor *fk = m.g(p + "fsmn_block.weight");
    ggml_tensor *vp = ggml_pad_ext(c, v, 0, 0, pad, pad, 0, 0, 0, 0);
    ggml_tensor *fsmn = v;
    for (int j = 0; j < K; j++) {
        auto sl = ggml_view_2d(c, vp, D, T, vp->nb[1], (size_t)j * vp->nb[1]);
        auto wj = ggml_view_1d(c, fk, D, (size_t)j * fk->nb[1]);
        fsmn = ggml_add(c, fsmn, ggml_mul(c, ggml_cont(c, sl), wj));
    }
    q = ggml_permute(c, ggml_reshape_3d(c, q, dk, H, T), 0, 2, 1, 3);
    k = ggml_permute(c, ggml_reshape_3d(c, k, dk, H, T), 0, 2, 1, 3);
    ggml_tensor *vh = ggml_cont(c, ggml_permute(c, ggml_reshape_3d(c, v, dk, H, T), 1, 2, 0, 3));
    ggml_tensor *kq = ggml_soft_max(c, ggml_scale(c, ggml_mul_mat(c, k, q), 1.0f / sqrtf((float)dk)));
    ggml_tensor *o = ggml_cont_2d(c, ggml_permute(c, ggml_mul_mat(c, vh, kq), 0, 2, 1, 3), D, T);
    return ggml_add(c, linear(c, m.g(p + "linear_out.weight"), m.g(p + "linear_out.bias"), o), fsmn);
}
static ggml_tensor *sanm_layer(ggml_context *c, EncoderWeights &m, const std::string &p, ggml_tensor *x,
                               int T, bool res) {
    auto r = x;
    auto h = layer_norm(c, x, m.g(p + "norm1.weight"), m.g(p + "norm1.bias"));
    auto sa = sanm_attention(c, m, p + "self_attn.", h, T);
    x = res ? ggml_add(c, r, sa) : sa;
    r = x;
    h = layer_norm(c, x, m.g(p + "norm2.weight"), m.g(p + "norm2.bias"));
    h = linear(c, m.g(p + "feed_forward.w_1.weight"), m.g(p + "feed_forward.w_1.bias"), h);
    h = ggml_relu(c, h);
    h = linear(c, m.g(p + "feed_forward.w_2.weight"), m.g(p + "feed_forward.w_2.bias"), h);
    return ggml_add(c, r, h);
}
static ggml_tensor *adaptor_layer(ggml_context *c, EncoderWeights &m, const std::string &p, ggml_tensor *x,
                                  int T) {
    const int D = m.c.adp_llm, H = m.c.adp_head, dk = D / H;
    auto r = x;
    auto h = layer_norm(c, x, m.g(p + "norm1.weight"), m.g(p + "norm1.bias"));
    auto q = ggml_permute(c,
                          ggml_reshape_3d(c,
                                          linear(c, m.g(p + "self_attn.linear_q.weight"),
                                                 m.g(p + "self_attn.linear_q.bias"), h),
                                          dk, H, T),
                          0, 2, 1, 3);
    auto k = ggml_permute(c,
                          ggml_reshape_3d(c,
                                          linear(c, m.g(p + "self_attn.linear_k.weight"),
                                                 m.g(p + "self_attn.linear_k.bias"), h),
                                          dk, H, T),
                          0, 2, 1, 3);
    auto vh = ggml_cont(c, ggml_permute(c,
                                        ggml_reshape_3d(c,
                                                        linear(c, m.g(p + "self_attn.linear_v.weight"),
                                                               m.g(p + "self_attn.linear_v.bias"), h),
                                                        dk, H, T),
                                        1, 2, 0, 3));
    auto kq = ggml_soft_max(c, ggml_scale(c, ggml_mul_mat(c, k, q), 1.0f / sqrtf((float)dk)));
    auto o = ggml_cont_2d(c, ggml_permute(c, ggml_mul_mat(c, vh, kq), 0, 2, 1, 3), D, T);
    x = ggml_add(c, r,
                 linear(c, m.g(p + "self_attn.linear_out.weight"), m.g(p + "self_attn.linear_out.bias"), o));
    r = x;
    h = layer_norm(c, x, m.g(p + "norm2.weight"), m.g(p + "norm2.bias"));
    h = linear(c, m.g(p + "feed_forward.w_1.weight"), m.g(p + "feed_forward.w_1.bias"), h);
    h = ggml_relu(c, h);
    h = linear(c, m.g(p + "feed_forward.w_2.weight"), m.g(p + "feed_forward.w_2.bias"), h);
    return ggml_add(c, r, h);
}
// fbank [T x F] -> adaptor out [T x adp_llm] row-major
static std::vector<float> encode(EncoderWeights &m, std::vector<float> fbank, int T, int F, Execution stop) {
    float sc = sqrtf((float)m.c.d_model);
    for (auto &v : fbank)
        v *= sc;
    add_position_encoding(fbank, T, F);

    auto context = graph_context();
    auto *c = context.get();
    ggml_tensor *inp = ggml_new_tensor_2d(c, GGML_TYPE_F32, F, T);
    ggml_set_input(inp);
    ggml_tensor *x = sanm_layer(c, m, "audio_encoder.encoders0.0.", inp, T, false);
    for (int i = 0; i < m.c.num_blocks - 1; i++)
        x = sanm_layer(c, m, "audio_encoder.encoders." + std::to_string(i) + ".", x, T, true);
    x = layer_norm(c, x, m.g("audio_encoder.after_norm.weight"), m.g("audio_encoder.after_norm.bias"));
    for (int i = 0; i < m.c.tp_blocks; i++)
        x = sanm_layer(c, m, "audio_encoder.tp_encoders." + std::to_string(i) + ".", x, T, true);
    x = layer_norm(c, x, m.g("audio_encoder.tp_norm.weight"), m.g("audio_encoder.tp_norm.bias"));
    x = linear(c, m.g("audio_adaptor.linear1.weight"), m.g("audio_adaptor.linear1.bias"), x);
    x = ggml_relu(c, x);
    x = linear(c, m.g("audio_adaptor.linear2.weight"), m.g("audio_adaptor.linear2.bias"), x);
    for (int i = 0; i < m.c.adp_layers; i++)
        x = adaptor_layer(c, m, "audio_adaptor.blocks." + std::to_string(i) + ".", x, T);
    ggml_set_output(x);
    return run_graph(c, x, {{inp, fbank}}, stop);
}

} // namespace
std::string transcribe_nano(const std::filesystem::path &root, std::span<const float> audio,
                            const Segments &segments, Execution stop) {
    EncoderWeights em(root / vocsp::funasr_files::kEncoder, stop);
    em.c.d_model = em.integer("funasr.enc.output_size", 512);
    em.c.n_head = em.integer("funasr.enc.attention_heads", 4);
    em.c.num_blocks = em.integer("funasr.enc.num_blocks", 50);
    em.c.tp_blocks = em.integer("funasr.enc.tp_blocks", 20);
    em.c.kernel = em.integer("funasr.enc.kernel_size", 11);
    em.c.adp_llm = em.integer("funasr.adp.llm_dim", 1024);
    em.c.adp_layers = em.integer("funasr.adp.n_layer", 2);
    em.c.adp_head = em.integer("funasr.adp.attention_heads", 8);

    if (em.c.n_head <= 0 || em.c.adp_head <= 0 || em.c.d_model <= 0 || em.c.adp_llm <= 0 ||
        em.c.d_model % em.c.n_head || em.c.adp_llm % em.c.adp_head)
        throw std::runtime_error("无效的 Nano 编码器维度");
    stop.check();
    llama_cpp::Session decoder(root / vocsp::funasr_files::kLlm, 2048, stop);
    if (decoder.embedding_size() != em.c.adp_llm)
        throw std::runtime_error("Nano 编码器与语言模型维度不匹配");
    const char *prefix =
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n语音转写：";
    const char *suffix = "<|im_end|>\n<|im_start|>assistant\n";
    auto pre = decoder.tokenize(prefix, false, true);
    auto suf = decoder.tokenize(suffix, false, true);

    std::string text;
    for (auto [start, end] : segments) {
        stop.check();
        int frames = 0;
        auto features = compute_features(audio.subspan(start, end - start), 7, 6, frames, stop);
        if (!frames)
            continue;
        auto embeddings = encode(em, std::move(features), frames, 560, stop);
        int n_audio = (frames + 7) / 8;
        if (embeddings.size() < static_cast<std::size_t>(n_audio) * em.c.adp_llm)
            throw std::runtime_error("Nano 声学特征维度不匹配");
        decoder.reset();
        decoder.decode_tokens(pre, false);
        decoder.decode_embeddings(std::span(embeddings).first(static_cast<std::size_t>(n_audio) * em.c.adp_llm), false);
        decoder.decode_tokens(suf, true);
        text += decoder.generate_greedy(512);
    }
    return text;
}
} // namespace voc::funasr
