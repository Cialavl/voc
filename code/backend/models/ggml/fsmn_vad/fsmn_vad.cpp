// Model graph adapted from FunASR runtime/llama.cpp (Apache-2.0).
module;
#include <ggml.h>
#include <gguf.h>

module voc.models.fsmn_vad;
import std;
import voc.inference.backends.ggml.cpu_graph;
import voc.models.funasr.common.features;

namespace voc::fsmn_vad {
using ggml::graph_context;
using ggml::linear;
using ggml::run_graph;
using ggml::Execution;
using ggml::Weights;
using funasr::compute_features;
Segments detect_speech(const std::filesystem::path &path, std::span<const float> audio, Execution stop) {
    Weights m(path, stop);
    int idim = m.integer("vad.input_dim", 400), pd = m.integer("vad.proj_dim", 128),
        nl = m.integer("vad.fsmn_layers", 4), lorder = m.integer("vad.lorder", 20),
        od = m.integer("vad.output_dim", 248), lm = m.integer("vad.lfr_m", 5), ln = m.integer("vad.lfr_n", 1);

    if (lm != 5 || ln != 1 || idim != 400 || od <= 0 || pd <= 0 || lorder <= 0 || nl <= 0)
        throw std::runtime_error("不支持的 FSMN-VAD 模型参数");
    int T = 0;
    auto feats = compute_features(audio, lm, ln, T, stop);
    if (!T)
        return {};
    const auto *shift = m.floats("cmvn.shift", idim);
    const auto *scale = m.floats("cmvn.scale", idim);
    for (int t = 0; t < T; t++)
        for (int d = 0; d < idim; d++)
            feats[(size_t)t * idim + d] = (feats[(size_t)t * idim + d] + shift[d]) * scale[d];

    auto context = graph_context();
    auto *c = context.get();
    ggml_tensor *x = ggml_new_tensor_2d(c, GGML_TYPE_F32, idim, T);
    ggml_set_input(x);
    ggml_tensor *h =
        linear(c, m.g("encoder.in_linear1.linear.weight"), m.g("encoder.in_linear1.linear.bias"), x);
    h = linear(c, m.g("encoder.in_linear2.linear.weight"), m.g("encoder.in_linear2.linear.bias"), h);
    h = ggml_relu(c, h);
    for (int i = 0; i < nl; i++) {
        std::string p = "encoder.fsmn." + std::to_string(i) + ".";
        ggml_tensor *z = ggml_mul_mat(c, m.g(p + "linear.linear.weight"), h);
        ggml_tensor *fk = m.g(p + "fsmn_block.conv_left.weight");
        ggml_tensor *zp = ggml_pad_ext(c, z, 0, 0, lorder - 1, 0, 0, 0, 0, 0);
        ggml_tensor *acc = z;
        // sl is a full-row slice of the contiguous padded tensor -> already contiguous, no ggml_cont needed
        for (int j = 0; j < lorder; j++) {
            auto sl = ggml_view_2d(c, zp, pd, T, zp->nb[1], (size_t)j * zp->nb[1]);
            auto wj = ggml_view_1d(c, fk, pd, (size_t)j * fk->nb[1]);
            acc = ggml_add(c, acc, ggml_mul(c, sl, wj));
        }
        ggml_tensor *a = linear(c, m.g(p + "affine.linear.weight"), m.g(p + "affine.linear.bias"), acc);
        h = ggml_relu(c, a);
    }
    h = linear(c, m.g("encoder.out_linear1.linear.weight"), m.g("encoder.out_linear1.linear.bias"), h);
    h = linear(c, m.g("encoder.out_linear2.linear.weight"), m.g("encoder.out_linear2.linear.bias"), h);
    h = ggml_soft_max(c, h);
    ggml_set_output(h);

    const auto sc = run_graph(c, h, {{x, feats}}, stop);
    if (sc.size() != static_cast<std::size_t>(od) * T)
        throw std::runtime_error("FSMN-VAD 输出维度错误");
    Segments segs;
    // ===== E2EVadModel state machine (host) -> speech segments [start_ms,end_ms] =====
    const int FR = 10;                         // ms per frame (frame_in_ms)
    const int win = 20;                        // window_size_ms 200 / 10
    const int s2s = 15, sp2s = 15;             // sil_to_speech / speech_to_sil thres (150/10)
    const int lookahead_end = 100 / FR;        // lookahead_time_end_point 100/10 = 10 (do_extend)
    const int max_seg = 30000 / FR;            // max_single_segment frames
    const int start_lookback = win + 200 / FR; // LatencyFrmNumAtStartPoint = 40
    // End-silence threshold from DEFAULT_SILENCE_SCHEDULE, stepped at chunk boundaries (chunk_size
    // 60000ms = 6000 frames). At each boundary, if mid-segment (InSpeech) or in_speech latched,
    // accumulated_ms += 60000; threshold = schedule(accumulated). Reset to 0 on each segment emit.
    const int CHUNK = 60000 / FR;
    int acc = 0, insp = 0;
    int max_end_sil, end_lookback;
    auto recompute = [&]() {
        int s;
        if (acc <= 10000)
            s = 2000;
        else if (acc <= 20000)
            s = 1000;
        else if (acc <= 30000)
            s = 800;
        else if (acc <= 40000)
            s = 600;
        else if (acc <= 50000)
            s = 400;
        else if (acc <= 60000)
            s = 200;
        else
            s = 100;
        int ms = s - 150;
        if (ms < 0)
            ms = 0;
        max_end_sil = ms / FR;
        end_lookback = max_end_sil - lookahead_end - 1;
        if (end_lookback < 0)
            end_lookback = 0;
    };
    recompute();
    std::vector<int> wbuf(win, 0);
    int wpos = 0, wsum = 0, pre = 0;
    int st = 0, cstart = -1, csil = 0, prev_end = 0;
    auto reset = [&]() {
        std::fill(wbuf.begin(), wbuf.end(), 0);
        wpos = 0;
        wsum = 0;
        pre = 0;
        csil = 0;
        st = 0;
        cstart = -1;
        acc = 0;
        insp = 0;
    };
    auto emit = [&](int s, int e) {
        if (s < prev_end)
            s = prev_end;
        if (s < 0)
            s = 0;
        if (e > T)
            e = T;
        if (e > s) {
            segs.push_back({s, e});
            prev_end = e;
        }
    };
    for (int t = 0; t < T; t++) {
        if (t > 0 && t % CHUNK == 0) {
            if (st == 1 || insp) {
                acc += 60000;
                insp = 1;
            }
            recompute();
        }
        float sil = sc[(size_t)t * od + 0];
        int fs = ((1.0f - sil) >= sil + 0.5f) ? 1 : 0; // speech_noise_thres=0.5
        wsum -= wbuf[wpos];
        wsum += fs;
        wbuf[wpos] = fs;
        wpos = (wpos + 1) % win;
        int ch;
        if (pre == 0 && wsum >= s2s) {
            pre = 1;
            ch = 3;
        } else if (pre == 1 && wsum <= sp2s) {
            pre = 0;
            ch = 1;
        } else
            ch = pre == 0 ? 0 : 2;
        if (ch == 3) {
            csil = 0;
            if (st == 0) {
                cstart = t - start_lookback;
                if (cstart < prev_end)
                    cstart = prev_end;
                if (cstart < 0)
                    cstart = 0;
                st = 1;
            } else if (st == 1 && t - cstart + 1 > max_seg) {
                emit(cstart, t);
                reset();
            }
        } else if (ch == 1 || ch == 2) {
            csil = 0;
            if (st == 1 && t - cstart + 1 > max_seg) {
                emit(cstart, t);
                reset();
            }
        } else {
            csil++;
            if (st == 1) {
                if (csil >= max_end_sil) {
                    emit(cstart, t - end_lookback);
                    reset();
                } else if (t - cstart + 1 > max_seg) {
                    emit(cstart, t);
                    reset();
                }
            }
        }
    }
    if (st == 1)
        emit(cstart, T);

    for (auto &[start, end] : segs) {
        start *= 160;
        end = std::min<int>(end * 160, audio.size());
    }
    return segs;
}
} // namespace voc::fsmn_vad
