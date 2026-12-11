module;

#include <cmath>
#include <cstddef>
#include <cstring>

module voc.models.neural_g2p.english;
import std;
import gsv.frontend.data;
import gsv.frontend.frontend_types;
import gsv.frontend.utf8;

extern "C++" {
namespace gsv::frontend::en {
namespace {

std::vector<float> copy_f32(const data::GsvfFile& file, std::string_view name) {
    const std::span<const std::uint8_t> bytes = file.section(name);
    std::vector<float> out(bytes.size() / sizeof(float));
    if (!out.empty()) {
        std::memcpy(out.data(), bytes.data(), out.size() * sizeof(float));
    }
    return out;
}

float sigmoid_f(float x) { return 1.0F / (1.0F + std::exp(-x)); }

}  // namespace

std::optional<Error> NeuralG2p::load(const data::GsvfFile& file) {
    graphemes_ = file.string_pool("graphemes");
    phonemes_ = file.string_pool("phonemes");
    if (graphemes_.size() != 29 || phonemes_.size() != 74) {
        return Error{"en_neural_data", "neural_g2p.bin graphemes/phonemes mismatch", {}};
    }
    for (std::size_t i = 0; i < graphemes_.size(); ++i) {
        g2idx_.emplace(graphemes_[i], static_cast<int>(i));
    }
    unk_id_ = g2idx_.at("<unk>");
    eos_id_ = g2idx_.at("</s>");
    enc_emb_ = copy_f32(file, "enc_emb");
    enc_w_ih_ = copy_f32(file, "enc_w_ih");
    enc_w_hh_ = copy_f32(file, "enc_w_hh");
    enc_b_ih_ = copy_f32(file, "enc_b_ih");
    enc_b_hh_ = copy_f32(file, "enc_b_hh");
    dec_emb_ = copy_f32(file, "dec_emb");
    dec_w_ih_ = copy_f32(file, "dec_w_ih");
    dec_w_hh_ = copy_f32(file, "dec_w_hh");
    dec_b_ih_ = copy_f32(file, "dec_b_ih");
    dec_b_hh_ = copy_f32(file, "dec_b_hh");
    fc_w_ = copy_f32(file, "fc_w");
    fc_b_ = copy_f32(file, "fc_b");
    if (enc_emb_.size() != graphemes_.size() * emb_ || dec_emb_.size() != phonemes_.size() * emb_ ||
        enc_w_ih_.size() != 3 * hidden_ * emb_ || enc_w_hh_.size() != 3 * hidden_ * hidden_ ||
        dec_w_ih_.size() != 3 * hidden_ * emb_ || dec_w_hh_.size() != 3 * hidden_ * hidden_ ||
        enc_b_ih_.size() != 3 * hidden_ || enc_b_hh_.size() != 3 * hidden_ ||
        dec_b_ih_.size() != 3 * hidden_ || dec_b_hh_.size() != 3 * hidden_ ||
        fc_w_.size() != phonemes_.size() * hidden_ || fc_b_.size() != phonemes_.size()) {
        return Error{"en_neural_data", "neural_g2p.bin array shape mismatch", {}};
    }
    // 特殊 id：<pad>=0, <unk>=1, </s>=2；decoder 起点是 <s>=2（phonemes 顺序见 g2p_en）
    sos_id_ = 2;
    end_id_ = 3;
    return std::nullopt;
}

void NeuralG2p::forward_gru(const float* x, const float* h, const std::vector<float>& w_ih,
                            const std::vector<float>& w_hh, const std::vector<float>& b_ih,
                            const std::vector<float>& b_hh, std::size_t in_dim, float* h_out) const {
    const std::size_t H = hidden_;
    const std::size_t G = 3 * H;
    std::vector<float> rzn_ih(G);
    std::vector<float> rzn_hh(G);
    for (std::size_t j = 0; j < G; ++j) {
        // np.matmul(x, w_ih.T) 再 + b_ih（先点积后加 bias，保持 Python 的浮点顺序）
        float dot = 0.0F;
        const float* row = w_ih.data() + j * in_dim;
        for (std::size_t k = 0; k < in_dim; ++k) {
            dot += x[k] * row[k];
        }
        rzn_ih[j] = dot + b_ih[j];
        float dot2 = 0.0F;
        const float* row2 = w_hh.data() + j * H;
        for (std::size_t k = 0; k < H; ++k) {
            dot2 += h[k] * row2[k];
        }
        rzn_hh[j] = dot2 + b_hh[j];
    }
    // rz = sigmoid(rz_ih + rz_hh)；r, z = split(rz, 2, -1)
    for (std::size_t j = 0; j < H; ++j) {
        const float r = sigmoid_f(rzn_ih[j] + rzn_hh[j]);
        const float z = sigmoid_f(rzn_ih[H + j] + rzn_hh[H + j]);
        const float n = std::tanh(rzn_ih[2 * H + j] + r * rzn_hh[2 * H + j]);
        h_out[j] = (1.0F - z) * n + z * h[j];
    }
}

int NeuralG2p::grapheme_id(std::string_view token) const {
    const auto it = g2idx_.find(token);
    return it == g2idx_.end() ? unk_id_ : it->second;
}

int NeuralG2p::grapheme_id(char32_t cp) const {
    const std::string token = gsv::utf8::encode(cp);
    const auto it = g2idx_.find(token);
    return it == g2idx_.end() ? unk_id_ : it->second;
}

std::vector<std::string> NeuralG2p::predict(std::string_view word) const {
    std::vector<int> ids;
    ids.reserve(word.size() + 1);
    for (std::size_t pos = 0; pos < word.size();) {
        const gsv::utf8::Decoded d = gsv::utf8::decode_at(word, pos);
        pos += d.bytes;
        ids.push_back(grapheme_id(d.cp));
    }
    ids.push_back(grapheme_id("</s>"));
    const std::size_t H = hidden_;
    std::vector<float> h(H, 0.0F);  // np.zeros float32
    // encoder
    for (const int id : ids) {
        const float* x = enc_emb_.data() + static_cast<std::size_t>(id) * emb_;
        forward_gru(x, h.data(), enc_w_ih_, enc_w_hh_, enc_b_ih_, enc_b_hh_, emb_, h.data());
    }
    // decoder
    std::vector<float> dec(dec_emb_.data() + static_cast<std::size_t>(sos_id_) * emb_,
                           dec_emb_.data() + static_cast<std::size_t>(sos_id_ + 1) * emb_);
    std::vector<int> preds;
    const std::size_t phoneme_count = phonemes_.size();
    for (int step = 0; step < 20; ++step) {
        forward_gru(dec.data(), h.data(), dec_w_ih_, dec_w_hh_, dec_b_ih_, dec_b_hh_, emb_, h.data());
        int best = 0;
        float best_score = 0.0F;
        for (std::size_t j = 0; j < phoneme_count; ++j) {
            float dot = 0.0F;
            const float* row = fc_w_.data() + j * H;
            for (std::size_t k = 0; k < H; ++k) {
                dot += h[k] * row[k];
            }
            const float logit = dot + fc_b_[j];
            if (j == 0 || logit > best_score) {
                best = static_cast<int>(j);
                best_score = logit;
            }
        }
        if (best == end_id_) {
            break;
        }
        preds.push_back(best);
        dec.assign(dec_emb_.data() + static_cast<std::size_t>(best) * emb_,
                   dec_emb_.data() + static_cast<std::size_t>(best + 1) * emb_);
    }
    std::vector<std::string> out;
    out.reserve(preds.size());
    for (const int id : preds) {
        if (id >= 0 && static_cast<std::size_t>(id) < phonemes_.size()) {
            out.emplace_back(phonemes_[static_cast<std::size_t>(id)]);
        }
    }
    return out;
}

}  // namespace gsv::frontend::en
} // extern "C++"
