// ============================================================================
// src/frontend/en/en_neural.hpp —— g2p_en checkpoint20 神经网络 OOV 读音
//
// 严格复刻 g2p_en 2.1.0 g2p.py 的 G2p.predict：
//   encode(word) = 每个字符的 grapheme id + ["</s>"]；encoder GRU(hidden=256) 取 last hidden
//   decoder 以 <s> 起步，最多 20 步 argmax，遇 </s>(id=3) 停止
//   GRU 重置门顺序 rzn：rz=[r|z]，n=tanh(n_ih + r*n_hh)，h=(1-z)*n + z*h
// Python 侧 h0 是 np.float32 zeros，matmul 全部 float32；本实现用 float 标量累加。
// ============================================================================
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "frontend/data/gsvf.hpp"
#include "frontend/frontend_types.hpp"

namespace gsv::frontend::en {

class NeuralG2p {
public:
    std::optional<Error> load(const data::GsvfFile& file);

    // G2p.predict(word)：返回音素字符串（可能含 <unk>/<pad>/<s>/</s>/UW，由上层过滤）
    std::vector<std::string> predict(std::string_view word) const;

private:
    void forward_gru(const float* x, const float* h, const std::vector<float>& w_ih,
                     const std::vector<float>& w_hh, const std::vector<float>& b_ih,
                     const std::vector<float>& b_hh, std::size_t in_dim, float* h_out) const;
    int grapheme_id(char32_t cp) const;
    int grapheme_id(std::string_view token) const;

    std::size_t hidden_ = 256;
    std::size_t emb_ = 256;
    std::vector<std::string_view> graphemes_;
    std::vector<std::string_view> phonemes_;
    std::vector<float> enc_emb_;
    std::vector<float> enc_w_ih_;
    std::vector<float> enc_w_hh_;
    std::vector<float> enc_b_ih_;
    std::vector<float> enc_b_hh_;
    std::vector<float> dec_emb_;
    std::vector<float> dec_w_ih_;
    std::vector<float> dec_w_hh_;
    std::vector<float> dec_b_ih_;
    std::vector<float> dec_b_hh_;
    std::vector<float> fc_w_;
    std::vector<float> fc_b_;
    std::unordered_map<std::string_view, int> g2idx_;
    int unk_id_ = 1;
    int eos_id_ = 2;
    int sos_id_ = 2;  // <s>
    int end_id_ = 3;  // </s>
};

}  // namespace gsv::frontend::en
