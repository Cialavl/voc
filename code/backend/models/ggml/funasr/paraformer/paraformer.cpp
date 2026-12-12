// Model graph adapted from FunASR runtime/llama.cpp (Apache-2.0).
module;
#include <ggml.h>
#include <gguf.h>

module voc.models.funasr.paraformer;
import std;
import voc.models.funasr.common.gguf_files;
import voc.inference.backends.ggml.cpu_graph;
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
struct ParaformerConfig {
    int d_model = 512, enc_head = 4, enc_blocks = 50, enc_kernel = 11, dec_blocks = 16, dec_att = 16,
        dec3 = 1, dec_head = 4, dec_kernel = 11, vocab = 8404;
    float tail = 0.45f, thresh = 1.0f;
};
struct ParaformerWeights : Weights {
    using Weights::Weights;
    ParaformerConfig c;
};
// FSMN depthwise (kernel stored [K,D]): out = sum_j w[:,j]*pad(v)[:, t+j]  (+ residual v)
static ggml_tensor *fsmn(ggml_context *c, ggml_tensor *v, ggml_tensor *fk, int D, int T, int K) {
    const int pad = (K - 1) / 2;
    ggml_tensor *vp = ggml_pad_ext(c, v, 0, 0, pad, pad, 0, 0, 0, 0);
    ggml_tensor *acc = v;
    for (int j = 0; j < K; j++) {
        auto sl = ggml_view_2d(c, vp, D, T, vp->nb[1], (size_t)j * vp->nb[1]);
        auto wj = ggml_view_1d(c, fk, D, (size_t)j * fk->nb[1]);
        acc = ggml_add(c, acc, ggml_mul(c, ggml_cont(c, sl), wj));
    }
    return acc;
}
// SAN-M encoder self-attn (fused qkv + fsmn)
static ggml_tensor *enc_attn(ggml_context *c, ParaformerWeights &m, const std::string &p, ggml_tensor *x,
                             int T) {
    const int D = m.c.d_model, H = m.c.enc_head, dk = D / H, K = m.c.enc_kernel;
    ggml_tensor *qkv = linear(c, m.g(p + "linear_q_k_v.weight"), m.g(p + "linear_q_k_v.bias"), x);
    size_t nb1 = qkv->nb[1];
    ggml_tensor *q = ggml_cont(c, ggml_view_2d(c, qkv, D, T, nb1, 0));
    ggml_tensor *k = ggml_cont(c, ggml_view_2d(c, qkv, D, T, nb1, (size_t)D * sizeof(float)));
    ggml_tensor *v = ggml_cont(c, ggml_view_2d(c, qkv, D, T, nb1, (size_t)2 * D * sizeof(float)));
    ggml_tensor *fm = fsmn(c, v, m.g(p + "fsmn_block.weight"), D, T, K);
    q = ggml_permute(c, ggml_reshape_3d(c, q, dk, H, T), 0, 2, 1, 3);
    k = ggml_permute(c, ggml_reshape_3d(c, k, dk, H, T), 0, 2, 1, 3);
    ggml_tensor *vh = ggml_cont(c, ggml_permute(c, ggml_reshape_3d(c, v, dk, H, T), 1, 2, 0, 3));
    ggml_tensor *kq = ggml_soft_max(c, ggml_scale(c, ggml_mul_mat(c, k, q), 1.0f / sqrtf((float)dk)));
    ggml_tensor *o = ggml_cont_2d(c, ggml_permute(c, ggml_mul_mat(c, vh, kq), 0, 2, 1, 3), D, T);
    return ggml_add(c, linear(c, m.g(p + "linear_out.weight"), m.g(p + "linear_out.bias"), o), fm);
}
static ggml_tensor *encoder_layer(ggml_context *c, ParaformerWeights &m, const std::string &p, ggml_tensor *x,
                                  int T, bool res) {
    auto r = x;
    auto h = layer_norm(c, x, m.g(p + "norm1.weight"), m.g(p + "norm1.bias"));
    auto sa = enc_attn(c, m, p + "self_attn.", h, T);
    x = res ? ggml_add(c, r, sa) : sa;
    r = x;
    h = layer_norm(c, x, m.g(p + "norm2.weight"), m.g(p + "norm2.bias"));
    h = linear(c, m.g(p + "feed_forward.w_1.weight"), m.g(p + "feed_forward.w_1.bias"), h);
    h = ggml_relu(c, h);
    h = linear(c, m.g(p + "feed_forward.w_2.weight"), m.g(p + "feed_forward.w_2.bias"), h);
    return ggml_add(c, r, h);
}
// decoder FFN-SANM: w_2(LayerNorm(relu(w_1(x))))   (w_2 has no bias)
static ggml_tensor *dec_ffn(ggml_context *c, ParaformerWeights &m, const std::string &p, ggml_tensor *x) {
    auto h = linear(c, m.g(p + "w_1.weight"), m.g(p + "w_1.bias"), x);
    h = ggml_relu(c, h);
    h = layer_norm(c, h, m.g(p + "norm.weight"), m.g(p + "norm.bias"));
    return ggml_mul_mat(c, m.g(p + "w_2.weight"), h);
}
// cross attn: q=linear_q(tgt)[D,N], kv=linear_k_v(mem)[2D,T]
static ggml_tensor *cross_attn(ggml_context *c, ParaformerWeights &m, const std::string &p, ggml_tensor *tgt,
                               ggml_tensor *mem, int N, int T) {
    const int D = m.c.d_model, H = m.c.dec_head, dk = D / H;
    ggml_tensor *q = linear(c, m.g(p + "linear_q.weight"), m.g(p + "linear_q.bias"), tgt);      // [D,N]
    ggml_tensor *kv = linear(c, m.g(p + "linear_k_v.weight"), m.g(p + "linear_k_v.bias"), mem); // [2D,T]
    size_t nb1 = kv->nb[1];
    ggml_tensor *k = ggml_cont(c, ggml_view_2d(c, kv, D, T, nb1, 0));
    ggml_tensor *v = ggml_cont(c, ggml_view_2d(c, kv, D, T, nb1, (size_t)D * sizeof(float)));
    q = ggml_permute(c, ggml_reshape_3d(c, q, dk, H, N), 0, 2, 1, 3);                             // [dk,N,H]
    k = ggml_permute(c, ggml_reshape_3d(c, k, dk, H, T), 0, 2, 1, 3);                             // [dk,T,H]
    ggml_tensor *vh = ggml_cont(c, ggml_permute(c, ggml_reshape_3d(c, v, dk, H, T), 1, 2, 0, 3)); // [T,dk,H]
    ggml_tensor *kq =
        ggml_soft_max(c, ggml_scale(c, ggml_mul_mat(c, k, q), 1.0f / sqrtf((float)dk))); // [T,N,H]
    ggml_tensor *o = ggml_cont_2d(c, ggml_permute(c, ggml_mul_mat(c, vh, kq), 0, 2, 1, 3), D, N);
    return linear(c, m.g(p + "linear_out.weight"), m.g(p + "linear_out.bias"), o);
}
static ggml_tensor *decoder_layer(ggml_context *c, ParaformerWeights &m, const std::string &p,
                                  ggml_tensor *tgt, ggml_tensor *mem, int N, int T) {
    const int D = m.c.d_model, K = m.c.dec_kernel;
    auto residual = tgt;
    auto h = layer_norm(c, tgt, m.g(p + "norm1.weight"), m.g(p + "norm1.bias"));
    h = dec_ffn(c, m, p + "feed_forward.", h); // FFN first
    auto y = layer_norm(c, h, m.g(p + "norm2.weight"), m.g(p + "norm2.bias"));
    auto sa =
        fsmn(c, y, m.g(p + "self_attn.fsmn_block.weight"), D, N, K); // FSMN self-attn (+residual y inside)
    auto x = ggml_add(c, residual, sa);
    residual = x;
    auto z = layer_norm(c, x, m.g(p + "norm3.weight"), m.g(p + "norm3.bias"));
    auto ca = cross_attn(c, m, p + "src_attn.", z, mem, N, T);
    return ggml_add(c, residual, ca);
}
static ggml_tensor *dec3_layer(ggml_context *c, ParaformerWeights &m, const std::string &p,
                               ggml_tensor *tgt) {
    auto h = layer_norm(c, tgt, m.g(p + "norm1.weight"), m.g(p + "norm1.bias"));
    return dec_ffn(c, m, p + "feed_forward.", h);
}
// Paraformer detok: tokens.json is BPE; join, drop "@@" continuations, "▁"(U+2581)->space.
static std::string pf_trim(const std::string &s) {
    size_t a = s.find_first_not_of(' ');
    if (a == std::string::npos)
        return "";
    size_t b = s.find_last_not_of(' ');
    return s.substr(a, b - a + 1);
}
static std::string detok_pf(const std::vector<int> &ids, const std::vector<std::string> &vocab) {
    std::string s;
    for (int id : ids) {
        if (id == 1 || id == 2)
            continue;
        if (id >= 0 && id < (int)vocab.size())
            s += vocab[id];
    }
    size_t p;
    while ((p = s.find("@@")) != std::string::npos)
        s.erase(p, 2);
    const std::string lb = "\xe2\x96\x81";
    while ((p = s.find(lb)) != std::string::npos)
        s.replace(p, 3, " ");
    return pf_trim(s);
}

} // namespace
std::string transcribe_paraformer(const std::filesystem::path &root, std::span<const float> audio,
                                  const Segments &segments, Execution stop) {
    ParaformerWeights m(root / vocsp::funasr_files::kParaformer, stop);
    auto *gg = m.metadata.get();
    m.c.enc_blocks = m.integer("pf.enc.num_blocks", 50);
    m.c.dec_blocks = m.integer("pf.dec.num_blocks", 16);
    m.c.dec_att = m.integer("pf.dec.att_layer_num", 16);
    m.c.dec3 = m.integer("pf.dec.decoders3", 1);
    m.c.vocab = m.integer("pf.vocab_size", 8404);
    m.c.tail = m.real("pf.predictor.tail_threshold", 0.45f);
    m.c.thresh = m.real("pf.predictor.threshold", 1.0f);
    std::vector<std::string> vocab;
    {
        int ki = gguf_find_key(gg, "pf.vocab");
        if (ki >= 0) {
            int nv = gguf_get_arr_n(gg, ki);
            vocab.resize(nv);
            for (int i = 0; i < nv; i++) {
                const char *s = gguf_get_arr_str(gg, ki, i);
                vocab[i] = s ? s : "";
            }
        }
    }

    const int D = m.c.d_model, F = 560, V = m.c.vocab;
    if (vocab.size() != V || V <= 0)
        throw std::runtime_error("Paraformer GGUF 词表与模型不匹配");
    const auto *shift = m.floats("cmvn.shift", F);
    const auto *scale = m.floats("cmvn.scale", F);
    const float *cw = m.floats("predictor.cif_conv1d.weight", D * D * 3); // [512,512,3] = [o][i][j]
    const float *cb = m.floats("predictor.cif_conv1d.bias", D);           // [512]
    const float *ow = m.floats("predictor.cif_output.weight", D);         // [1,512]
    float ob = (m.floats("predictor.cif_output.bias", 1))[0];

    // Full pipeline (fbank -> CMVN -> encoder -> CIF -> decoder) on one wav window; returns text.
    auto run_seg = [&](std::span<const float> wav) -> std::string {
        int T = 0;
        auto fb = compute_features(wav, 7, 6, T, stop);
        if (T < 1)
            return "";
        for (int t = 0; t < T; t++)
            for (int d = 0; d < F; d++)
                fb[(size_t)t * F + d] = (fb[(size_t)t * F + d] + shift[d]) * scale[d]; // CMVN
        {
            float sc = sqrtf((float)D);
            for (auto &v : fb)
                v *= sc;
        }
        add_position_encoding(fb, T, F);
        std::vector<float> enc;
        {
            auto context = graph_context();
            auto *c = context.get();
            ggml_tensor *x = ggml_new_tensor_2d(c, GGML_TYPE_F32, F, T);
            ggml_set_input(x);
            ggml_tensor *h = encoder_layer(c, m, "encoder.encoders0.0.", x, T, false);
            for (int i = 0; i < m.c.enc_blocks - 1; i++)
                h = encoder_layer(c, m, "encoder.encoders." + std::to_string(i) + ".", h, T, true);
            h = layer_norm(c, h, m.g("encoder.after_norm.weight"), m.g("encoder.after_norm.bias"));
            ggml_set_output(h);
            enc = run_graph(c, h, {{x, fb}}, stop);
        } // enc row-major [T,D]
        if (enc.size() != static_cast<std::size_t>(T) * D)
            throw std::runtime_error("Paraformer 编码维度错误");
        // ===== CIF predictor (host): conv1d(k3,pad1)+residual+relu -> cif_output -> sigmoid -> alpha =====
        std::vector<float> outp((size_t)T * D);
        std::vector<float> alphas(T);
        for (int t = 0; t < T; t++) {
            stop.check();
            for (int o = 0; o < D; o++) {
                float acc = cb[o];
                for (int j = 0; j < 3; j++) {
                    int tt = t + j - 1;
                    if (tt < 0 || tt >= T)
                        continue;
                    const float *ev = &enc[(size_t)tt * D];
                    const float *wo = &cw[(size_t)o * D * 3];
                    for (int i = 0; i < D; i++)
                        acc += wo[i * 3 + j] * ev[i];
                }
                outp[(size_t)t * D + o] = acc + enc[(size_t)t * D + o];
            }
            float a = ob;
            for (int o = 0; o < D; o++) {
                float r = outp[(size_t)t * D + o];
                if (r < 0)
                    r = 0;
                a += ow[o] * r;
            }
            float s = 1.0f / (1.0f + expf(-a));
            alphas[t] = s > 0 ? s : 0;
        }
        std::vector<float> hid = enc;
        hid.resize((size_t)(T + 1) * D, 0.0f);
        std::vector<float> al = alphas;
        al.push_back(m.c.tail);
        int L = T + 1;
        std::vector<float> acoustic;
        acoustic.reserve(64 * D);
        float integrate = 0;
        std::vector<float> frame(D, 0.0f);
        for (int t = 0; t < L; t++) {
            float alpha = al[t];
            float dc = 1.0f - integrate;
            integrate += alpha;
            bool fire = integrate >= m.c.thresh;
            float cur = fire ? dc : alpha;
            float rem = alpha - cur;
            for (int d = 0; d < D; d++)
                frame[d] += cur * hid[(size_t)t * D + d];
            if (fire) {
                acoustic.insert(acoustic.end(), frame.begin(), frame.end());
                integrate -= 1.0f;
                for (int d = 0; d < D; d++)
                    frame[d] = rem * hid[(size_t)t * D + d];
            }
        }
        int N = acoustic.size() / D;
        if (N < 1)
            return "";
        std::vector<float> logits;
        {
            auto context = graph_context();
            auto *c = context.get();
            ggml_tensor *tgt = ggml_new_tensor_2d(c, GGML_TYPE_F32, D, N);
            ggml_set_input(tgt);
            ggml_tensor *mem = ggml_new_tensor_2d(c, GGML_TYPE_F32, D, T);
            ggml_set_input(mem);
            ggml_tensor *x = tgt;
            for (int i = 0; i < m.c.dec_att; i++)
                x = decoder_layer(c, m, "decoder.decoders." + std::to_string(i) + ".", x, mem, N, T);
            for (int i = 0; i < m.c.dec3; i++)
                x = dec3_layer(c, m, "decoder.decoders3." + std::to_string(i) + ".", x);
            x = layer_norm(c, x, m.g("decoder.after_norm.weight"), m.g("decoder.after_norm.bias"));
            x = linear(c, m.g("decoder.output_layer.weight"), m.g("decoder.output_layer.bias"), x); // [V,N]
            ggml_set_output(x);
            logits = run_graph(c, x, {{tgt, acoustic}, {mem, enc}}, stop);
        }
        if (logits.size() != static_cast<std::size_t>(N) * V)
            throw std::runtime_error("Paraformer 解码维度错误");
        std::vector<int> seg_ids;
        seg_ids.reserve(N);
        for (int n = 0; n < N; n++) {
            const float *col = &logits[(size_t)n * V];
            int am = 0;
            float best = col[0];
            for (int v = 1; v < V; v++)
                if (col[v] > best) {
                    best = col[v];
                    am = v;
                }
            seg_ids.push_back(am);
        }
        return detok_pf(seg_ids, vocab);
    };
    std::string text;
    for (auto [start, end] : segments) {
        stop.check();
        text += run_seg(audio.subspan(start, end - start));
    }
    return text;
}
} // namespace voc::funasr
