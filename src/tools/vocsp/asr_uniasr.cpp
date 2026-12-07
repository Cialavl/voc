#include "tools/vocsp/asr_uniasr.h"

#include <stdexcept>

#ifdef VOCSP_WITH_UNIASR

#include "tools/vocsp/asr_download.h"
#include "rvc/io/checkpoint.hpp"

#include <boost/json.hpp>
#include <torch/torch.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <unordered_map>
#include <vector>

namespace voc::vocsp {
namespace {

namespace fs = std::filesystem;
using torch::Tensor;
using I64 = std::int64_t;
constexpr I64 kChannels = 320;
constexpr I64 kHeads = 4;
constexpr I64 kBeam = 5;
constexpr I64 kEos = 2;
constexpr auto kFloat = torch::kFloat32;

constexpr AsrAsset kAssets[] = {
    {L"model.pt", L"https://modelscope.cn/api/v1/models/iic/speech_UniASR_asr_2pass-cantonese-CHS-16k-common-vocab1468-tensorflow1-online/repo?Revision=master&FilePath=model.pt",
     391745354, "b2693149434bf8e769a8dfc9768f076f01d37ddc577726a132ddf60c967c962b"},
    {L"tokens.json", L"https://modelscope.cn/api/v1/models/iic/speech_UniASR_asr_2pass-cantonese-CHS-16k-common-vocab1468-tensorflow1-online/repo?Revision=master&FilePath=tokens.json",
     28345, "c1ffb67d9155e48fef4bfbab6de65dea04501439c5e340ceaff5ec00002d92d6"},
    {L"am.mvn", L"https://modelscope.cn/api/v1/models/iic/speech_UniASR_asr_2pass-cantonese-CHS-16k-common-vocab1468-tensorflow1-online/repo?Revision=master&FilePath=am.mvn",
     11246, "5bd22ba016d01e62223e11b9eb8d8ad4482d93f93e9425185271b8418a51dd58"},
};

std::string read_small(const fs::path& path) {
    if (fs::file_size(path) > 1 << 20) throw std::runtime_error("UniASR 元数据异常过长");
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("无法读取 UniASR 元数据");
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

Tensor read_cmvn(const std::string& source, std::string_view tag) {
    auto first = source.find(tag);
    if (first == std::string::npos) throw std::runtime_error("缺少 UniASR CMVN 变换");
    first = source.find('[', first);
    const auto last = source.find(']', first);
    if (first == std::string::npos || last == std::string::npos) throw std::runtime_error("UniASR CMVN 格式错误");
    std::istringstream coefficients(source.substr(first + 1, last - first - 1));
    std::vector<float> values{std::istream_iterator<float>(coefficients), std::istream_iterator<float>()};
    if (values.size() != 560) throw std::runtime_error("UniASR CMVN 维度错误");
    return torch::tensor(values, kFloat);
}

// Kaldi log power filterbank, contextual stacking and the released CMVN.
Tensor features(std::span<const float> audio, const Tensor& shift, const Tensor& scale) {
    const I64 count = static_cast<I64>(audio.size());
    if (count < 160) throw std::runtime_error("粤语音频不足 10 毫秒");
    const I64 frame_size = std::min<I64>(400, count);
    const I64 fft_size = std::bit_ceil(static_cast<unsigned>(frame_size));
    const auto samples = torch::from_blob(const_cast<float*>(audio.data()), {count}, kFloat) * 32768.0f;
    auto frames = samples.unfold(0, frame_size, 160);
    frames = frames - frames.mean(1, true);
    const auto preemphasis = torch::cat({frames.narrow(1, 0, 1), frames.narrow(1, 0, frame_size - 1)}, 1);
    const auto window = torch::hamming_window(frame_size, false, kFloat);
    const auto power = torch::fft_rfft((frames - 0.97f * preemphasis) * window, fft_size, -1).abs().square();
    const auto low = 1127.0 * std::log1p(20.0 / 700.0);
    const auto high = 1127.0 * std::log1p(8000.0 / 700.0);
    const auto step = (high - low) / 81.0;
    const auto edges = low + torch::arange(80, kFloat) * step;
    const auto bins = 1127.0 * torch::log1p(torch::arange(fft_size / 2, kFloat) * (16000.0 / (700.0 * fft_size)));
    const auto up = (bins.unsqueeze(1) - edges) / step;
    const auto down = (edges + step * 2 - bins.unsqueeze(1)) / step;
    const auto weights = torch::minimum(up, down).clamp_min(0);
    const auto logmel = power.narrow(1, 0, fft_size / 2).matmul(weights).clamp_min(std::numeric_limits<float>::epsilon()).log();
    const auto lfr_frames = (logmel.size(0) + 5) / 6;
    const auto ids = (torch::arange(lfr_frames, torch::kInt64).unsqueeze(1) * 6 + torch::arange(-3, 4, torch::kInt64))
        .clamp(0, logmel.size(0) - 1).flatten();
    return (logmel.index_select(0, ids).reshape({1, lfr_frames, 560}) + shift) * scale;
}

struct Weights {
    explicit Weights(const fs::path& file) {
        auto loaded = rvc::io::load_checkpoint_value(file);
        if (!loaded) throw std::runtime_error("读取 UniASR 检查点失败：" + loaded.error());
        for (const auto& [name, value] : loaded->as_dict()) {
            if (name.is_string() && value.is_tensor()) tensors.emplace(name.as_string(), value.as_tensor().to(kFloat));
        }
    }

    const Tensor& get(const std::string& name) const {
        const auto found = tensors.find(name);
        if (found == tensors.end()) throw std::runtime_error("UniASR 检查点缺少参数 " + name);
        return found->second;
    }

    Tensor linear(const Tensor& x, const std::string& name, bool bias = true) const {
        return torch::linear(x, get(name + ".weight"), bias ? get(name + ".bias") : Tensor{});
    }

    Tensor norm(const Tensor& x, const std::string& name) const {
        return torch::layer_norm(x, {x.size(-1)}, get(name + ".weight"), get(name + ".bias"), 1e-12);
    }

    std::unordered_map<std::string, Tensor> tensors;
};

// From the model's normal decoding profile. Padding and stride differ between the two encoders.
struct ChunkGeometry {
    I64 size, stride, left, shift;
    I64 unit() const { return size + shift; }
};
constexpr ChunkGeometry kFirst{20, 10, 5, 5};
constexpr ChunkGeometry kSecond{45, 35, 5, 10};

struct Chunked {
    Tensor signal;
    Tensor valid;
    Tensor attention;
    Tensor central;
    I64 unit;
};

Chunked chunk_features(Tensor x, ChunkGeometry g) {
    const auto frames = x.size(1);
    const auto period = g.unit();
    const auto chunks = (frames + g.stride - 1) / g.stride;
    const auto length = (chunks - 1) * period + g.shift + g.left + frames - (chunks - 1) * g.stride;
    const auto positions = torch::arange(length, torch::kInt64);
    const auto within = positions.remainder(period);
    const auto group = torch::floor_divide(positions, period);
    const auto index = group * g.stride + within - g.shift - g.left;
    const auto valid = within.ge(g.shift);
    const auto keep = valid & index.ge(0) & index.lt(frames);
    const auto central = within.ge(g.shift + g.left) & within.lt(g.shift + g.left + g.stride);
    auto signal = x.index_select(1, index.clamp(0, frames - 1)) * keep.reshape({1, length, 1});
    // The checkpoint has no cross-chunk encoder attention. Keep its block
    // diagonal mask in batch form to avoid quadratic allocation for long input.
    const auto batch_mask = torch::constant_pad_nd(valid, {0, chunks * period - length}, false).reshape({chunks, period});
    const auto attn = (batch_mask.unsqueeze(2) & batch_mask.unsqueeze(1)).unsqueeze(1);
    return {std::move(signal), valid.reshape({1, length, 1}), attn, central, period};
}

Tensor heads(const Tensor& x) {
    return x.reshape({x.size(0), x.size(1), kHeads, x.size(2) / kHeads}).transpose(1, 2);
}

Tensor attend(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& mask = {}) {
    auto score = torch::matmul(q * (1.0 / std::sqrt(static_cast<double>(q.size(-1)))), k.transpose(-1, -2));
    if (mask.defined()) score = score.masked_fill(~mask, -std::numeric_limits<float>::infinity());
    auto probs = score.softmax(-1);
    if (mask.defined()) probs = probs.masked_fill(~mask, 0.0);
    return probs.matmul(v).transpose(1, 2).reshape({q.size(0), q.size(2), q.size(1) * q.size(3)});
}

Tensor encode_layer(const Weights& w, const Chunked& layout, const Tensor& input, const std::string& layer) {
    const auto att = layer + ".self_attn";
    const auto qkv = w.linear(w.norm(input, layer + ".norm1"), att + ".linear_q_k_v").chunk(3, -1);
    const auto& taps = w.get(att + ".fsmn_block.weight");
    const auto cached = qkv[2] * layout.valid;
    const auto memory = torch::conv1d(cached.transpose(1, 2), taps, {}, {1}, {taps.size(2) / 2}, {1}, kChannels)
        .transpose(1, 2) + cached;
    const auto chunks = layout.attention.size(0);
    const auto length = input.size(1);
    const auto chunk_heads = [&](const Tensor& x) {
        return heads(torch::constant_pad_nd(x, {0, 0, 0, chunks * layout.unit - length}, 0)
            .reshape({chunks, layout.unit, kChannels}));
    };
    const auto attended = attend(chunk_heads(qkv[0]), chunk_heads(qkv[1]), chunk_heads(qkv[2]), layout.attention)
        .reshape({1, -1, kChannels}).narrow(1, 0, length);
    auto out = w.linear(attended, att + ".linear_out") + memory * layout.valid;
    if (input.size(-1) == out.size(-1)) out = out + input;
    const auto ff = layer + ".feed_forward";
    return out + w.linear(w.linear(w.norm(out, layer + ".norm2"), ff + ".w_1").relu(), ff + ".w_2");
}

Chunked encode(const Weights& w, const Tensor& features, const std::string& name, I64 blocks,
               ChunkGeometry geometry, std::stop_token stop) {
    const auto band = features.size(2) / 2;
    const auto inv_timescale = torch::exp(torch::arange(band, kFloat) * (-std::log(10000.0) / (band - 1)));
    const auto positions = torch::arange(1, features.size(1) + 1, kFloat).unsqueeze(1) * inv_timescale;
    auto layout = chunk_features(features * std::sqrt(static_cast<double>(kChannels)) +
        torch::cat({positions.sin(), positions.cos()}, -1), geometry);
    auto hidden = encode_layer(w, layout, layout.signal, name + ".encoders0.0");
    for (I64 index = 0; index < blocks - 1 && !stop.stop_requested(); ++index) {
        hidden = encode_layer(w, layout, hidden, name + ".encoders." + std::to_string(index));
    }
    layout.signal = w.norm(hidden, name + ".after_norm");
    return layout;
}

struct Prediction {
    std::vector<Tensor> acoustic;
    std::vector<I64> fire_positions;
};

Prediction predict(const Weights& w, const Chunked& encoded, std::stop_token stop) {
    const auto signal = encoded.signal * encoded.valid;
    const auto ctx = torch::conv1d(signal.transpose(1, 2), w.get("predictor2.cif_conv1d.weight"),
        w.get("predictor2.cif_conv1d.bias"), {1}, {1}).transpose(1, 2).relu();
    const auto alpha = (w.linear(ctx, "predictor2.cif_output").sigmoid().flatten() * encoded.central).contiguous();
    Prediction result;
    auto sum = torch::zeros({1, 1, kChannels}, kFloat);
    float accumulated = 0;
    const auto* gates = alpha.data_ptr<float>();
    for (I64 frame = 0; frame < alpha.numel() && !stop.stop_requested(); ++frame) {
        const auto gate = gates[frame];
        if (gate <= 0) continue;
        auto x = signal.narrow(1, frame, 1);
        const auto mass = accumulated + gate;
        if (mass >= 1.0f) {
            result.acoustic.push_back(sum + x * (1.0f - accumulated));
            result.fire_positions.push_back(frame);
            accumulated = mass - 1.0f;
            sum = x * accumulated;
        } else {
            accumulated = mass;
            sum = sum + x * gate;
        }
    }
    return result;
}

Tensor decoder_ff(const Weights& w, const Tensor& x, const std::string& layer) {
    const auto ff = layer + ".feed_forward";
    const auto activation = w.linear(w.norm(x, layer + ".norm1"), ff + ".w_1").relu();
    return w.linear(w.norm(activation, ff + ".norm"), ff + ".w_2", false);
}

struct Hypothesis {
    float score = 0;
    std::vector<I64> tokens{1};
    std::vector<Tensor> cache = std::vector<Tensor>(12);
};

std::pair<Tensor, Tensor> keys_values(const Weights& w, const Tensor& input, const std::string& att) {
    const auto kv = w.linear(input, att + ".linear_k_v").chunk(2, -1);
    return {heads(kv[0]), heads(kv[1])};
}

std::vector<I64> decode(const Weights& w, const Chunked& encoded, const Prediction& prediction, std::stop_token stop) {
    const auto tokens = static_cast<I64>(prediction.acoustic.size());
    if (!tokens) return {};
    const auto zero_hint = torch::zeros({1, 1, kChannels}, kFloat);
    const auto max_steps = tokens + 5;
    const auto no_score = -std::numeric_limits<float>::infinity();
    std::vector<Hypothesis> active(1);
    Hypothesis best;
    best.score = no_score;
    std::vector<float> ended_scores(max_steps + 3, no_score);
    for (I64 step = 0; step < max_steps && !active.empty() && !stop.stop_requested(); ++step) {
        const auto& acoustic = step < tokens ? prediction.acoustic[step] : zero_hint;
        const auto position = prediction.fire_positions[std::min(step, tokens - 1)];
        const auto offset = position / kSecond.unit() * kSecond.unit() + kSecond.shift;
        const auto count = std::min(kSecond.size, encoded.signal.size(1) - offset);
        const auto memory = encoded.signal.narrow(1, offset, count);
        std::vector<std::pair<Tensor, Tensor>> context;
        for (I64 layer = 0; layer < 6; ++layer) {
            context.push_back(keys_values(w, memory, "decoder2.decoders." + std::to_string(layer) + ".src_attn"));
        }
        std::vector<Hypothesis> candidates;
        for (auto& hypothesis : active) {
            auto embedding = w.get("decoder2.embed.0.weight")[hypothesis.tokens.back()].reshape({1, 1, kChannels});
            auto x = decoder_ff(w, torch::cat({embedding, acoustic}, -1), "decoder2.embed_concat_ffn.0");
            auto history = hypothesis.cache;
            for (I64 i = 0; i < 12; ++i) {
                const auto layer = i < 6 ? "decoder2.decoders." + std::to_string(i)
                    : "decoder2.decoders2." + std::to_string(i - 6);
                const auto current = w.norm(decoder_ff(w, x, layer), layer + ".norm2");
                const auto transposed = current.transpose(1, 2);
                const auto& taps = w.get(layer + ".self_attn.fsmn_block.weight");
                auto state = history[i].defined() ? torch::cat({history[i].slice(2, 1), transposed}, 2)
                    : torch::constant_pad_nd(transposed, {taps.size(2) - 1, 0}, 0);
                x = x + current + torch::conv1d(state, taps, {}, {1}, {0}, {1}, kChannels).transpose(1, 2);
                history[i] = std::move(state);
                if (i < 6) {
                    const auto att = layer + ".src_attn";
                    const auto q = heads(w.linear(w.norm(x, layer + ".norm3"), att + ".linear_q"));
                    x = x + w.linear(attend(q, context[i].first, context[i].second), att + ".linear_out");
                }
            }
            x = decoder_ff(w, x, "decoder2.decoders3.0");
            const auto logits = w.linear(w.norm(x, "decoder2.after_norm"), "decoder2.output_layer").flatten().log_softmax(-1);
            const auto [scores, ids] = logits.topk(kBeam);
            for (I64 choice = 0; choice < kBeam; ++choice) {
                Hypothesis next{hypothesis.score + scores[choice].item<float>(), hypothesis.tokens, history};
                next.tokens.push_back(ids[choice].item<I64>());
                candidates.push_back(std::move(next));
            }
        }
        std::ranges::stable_sort(candidates, std::greater{}, &Hypothesis::score);
        active.clear();
        for (I64 rank = 0; rank < std::min<I64>(kBeam, candidates.size()); ++rank) {
            auto& candidate = candidates[rank];
            if (step == max_steps - 1) candidate.tokens.push_back(kEos);
            if (candidate.tokens.back() == kEos) {
                auto& length_score = ended_scores[candidate.tokens.size()];
                length_score = std::max(length_score, candidate.score);
                if (candidate.score > best.score) best = std::move(candidate);
            } else {
                active.push_back(std::move(candidate));
            }
        }
        // End decoding after three successive lengths have much worse scores
        // than the best completed hypothesis.
        if (step >= 2 && best.score != no_score) {
            const auto recent = std::span(ended_scores).subspan(step - 2, 3);
            if (std::ranges::all_of(recent, [&](float score) { return score != no_score && score - best.score < -10.f; })) break;
        }
    }
    return best.tokens;
}

} // namespace

struct UniAsr::Impl {
    explicit Impl(const fs::path& models) : weights(models / L"model.pt") {
        const auto tokenizer = boost::json::parse(read_small(models / L"tokens.json"));
        for (const auto& token : tokenizer.as_array()) vocabulary.emplace_back(token.as_string().c_str());
        const auto count = static_cast<I64>(vocabulary.size());
        if (count <= kEos || vocabulary[kEos] != "</s>" ||
            weights.get("decoder2.embed.0.weight").size(0) != count ||
            weights.get("decoder2.output_layer.weight").size(0) != count) {
            throw std::runtime_error("粤语 UniASR 词表与检查点不匹配");
        }
        const auto cmvn = read_small(models / L"am.mvn");
        shift = read_cmvn(cmvn, "<AddShift>");
        scale = read_cmvn(cmvn, "<Rescale>");
    }

    Weights weights;
    std::vector<std::string> vocabulary;
    Tensor shift, scale;
};

UniAsr::UniAsr(const fs::path& models) : impl_(std::make_unique<Impl>(models)) {}
UniAsr::~UniAsr() = default;

bool UniAsr::prepare(const fs::path& models, std::stop_token stop) {
    for (const auto& asset : kAssets) if (!ensure_asr_asset(models, asset, stop, true)) return false;
    return true;
}

std::string UniAsr::transcribe(std::span<const float> audio, std::stop_token stop) const {
    if (stop.stop_requested()) return {};
    torch::InferenceMode inference;
    const auto x = features(audio, impl_->shift, impl_->scale);
    const auto first = encode(impl_->weights, x, "encoder", 35, kFirst, stop);
    if (stop.stop_requested()) return {};
    const auto central = first.central.nonzero().flatten();
    const auto residual = torch::cat({x, first.signal.index_select(1, central)}, -1).transpose(1, 2);
    const auto reduced = torch::conv1d(torch::constant_pad_nd(residual, {0, 1}, 0), impl_->weights.get("stride_conv.conv.weight"),
        impl_->weights.get("stride_conv.conv.bias"), {2}).relu().transpose(1, 2);
    const auto second = encode(impl_->weights, reduced, "encoder2", 20, kSecond, stop);
    if (stop.stop_requested()) return {};
    const auto pred = predict(impl_->weights, second, stop);
    std::string output;
    bool join_latin = false;
    for (const auto id : decode(impl_->weights, second, pred, stop)) {
        if (id <= kEos || id >= static_cast<I64>(impl_->vocabulary.size())) continue;
        auto token = impl_->vocabulary[id];
        if (token.empty() || token.front() == '<' || token == "<OOV>") continue;
        const bool continuation = token.ends_with("@@");
        if (continuation) token.resize(token.size() - 2);
        if (token.empty()) continue;
        if (!join_latin && !output.empty() && static_cast<unsigned char>(token.front()) < 128 &&
            static_cast<unsigned char>(output.back()) < 128) output += ' ';
        output += token;
        join_latin = continuation;
    }
    return output;
}

} // namespace voc::vocsp

#else

namespace voc::vocsp {

struct UniAsr::Impl {};
UniAsr::UniAsr(const std::filesystem::path&) { throw std::runtime_error("此构建未启用原生 UniASR 张量加载"); }
UniAsr::~UniAsr() = default;
bool UniAsr::prepare(const std::filesystem::path&, std::stop_token) { throw std::runtime_error("此构建未启用原生 UniASR"); }
std::string UniAsr::transcribe(std::span<const float>, std::stop_token) const { return {}; }

} // namespace voc::vocsp

#endif
