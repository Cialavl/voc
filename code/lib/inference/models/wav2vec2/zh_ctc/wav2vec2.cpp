#include "lib/inference/models/wav2vec2/zh_ctc/wav2vec2.h"

#include "lib/foundation/paths/fsutil.h"
#include "lib/foundation/text/text.h"

#include <torch/script.h>
#include <torch/serialize.h>

#include <boost/json.hpp>

#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <print>
#include <format>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <unordered_map>
#include <string>
#include <vector>

namespace voc::vocsp {
namespace {

constexpr int kHidden = 1024;
constexpr int kHeads = 16;
constexpr int kLayers = 24;
constexpr int kConvDim = 512;
constexpr int kPosKernel = 128;
constexpr int kPosPadding = 64;
constexpr int kPosGroups = 16;
constexpr double kLnEps = 1e-5;

// safetensors：8 字节小端头长度 + JSON 头 + 连续张量数据。用 mmap 零拷贝，
// 张量直接指向映射内存（Boost.JSON 只用来解析 JSON 头）。
class MappedFile {
public:
    MappedFile() = default;
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    ~MappedFile() {
        if (view_) UnmapViewOfFile(view_);
        if (mapping_) CloseHandle(mapping_);
        if (file_ != INVALID_HANDLE_VALUE) CloseHandle(file_);
    }

    bool open(const std::string& utf8_path, std::string& error) {
        file_ = CreateFileW(voc::to_path(utf8_path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file_ == INVALID_HANDLE_VALUE) {
            error = "打不开 safetensors：" + utf8_path;
            return false;
        }
        LARGE_INTEGER size{};
        GetFileSizeEx(file_, &size);
        size_ = static_cast<std::size_t>(size.QuadPart);
        mapping_ = CreateFileMappingW(file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!mapping_) {
            error = "CreateFileMapping 失败";
            return false;
        }
        view_ = static_cast<unsigned char*>(MapViewOfFile(mapping_, FILE_MAP_READ, 0, 0, 0));
        if (!view_) {
            error = "MapViewOfFile 失败";
            return false;
        }
        return true;
    }

    const unsigned char* data() const { return view_; }
    std::size_t size() const { return size_; }

private:
    HANDLE file_ = INVALID_HANDLE_VALUE;
    HANDLE mapping_ = nullptr;
    unsigned char* view_ = nullptr;
    std::size_t size_ = 0;
};

torch::ScalarType scalar_type_of(const std::string& dtype) {
    if (dtype == "F32") return torch::kFloat32;
    if (dtype == "F16") return torch::kFloat16;
    if (dtype == "BF16") return torch::kBFloat16;
    if (dtype == "F64") return torch::kFloat64;
    if (dtype == "I64") return torch::kInt64;
    if (dtype == "I32") return torch::kInt32;
    if (dtype == "I16") return torch::kInt16;
    if (dtype == "I8") return torch::kInt8;
    if (dtype == "U8") return torch::kUInt8;
    if (dtype == "BOOL") return torch::kBool;
    throw std::runtime_error("不支持的 safetensors dtype：" + dtype);
}

void load_safetensors(const std::string& path, MappedFile& mapped,
                      std::unordered_map<std::string, torch::Tensor>& out) {
    std::string error;
    if (!mapped.open(path, error)) throw std::runtime_error(error);
    const unsigned char* base = mapped.data();
    if (mapped.size() < 8) throw std::runtime_error("safetensors 文件过小");

    std::uint64_t header_length = 0;
    for (int i = 7; i >= 0; --i) header_length = (header_length << 8) | base[static_cast<std::size_t>(i)];
    const std::size_t data_begin = 8 + static_cast<std::size_t>(header_length);
    if (data_begin > mapped.size()) throw std::runtime_error("safetensors 头长度非法");

    const std::string_view header(reinterpret_cast<const char*>(base + 8), static_cast<std::size_t>(header_length));
    const auto doc = boost::json::parse(header);
    for (const auto& entry : doc.as_object()) {
        const auto& meta = entry.value().as_object();
        if (!meta.if_contains("dtype")) continue;   // __metadata__ 之类的非张量条目
        const auto dtype_view = meta.at("dtype").as_string();
        const std::string dtype(dtype_view.data(), dtype_view.size());
        const auto& shape_json = meta.at("shape").as_array();
        const auto& offsets = meta.at("data_offsets").as_array();
        std::vector<int64_t> sizes;
        sizes.reserve(shape_json.size());
        for (const auto& dim : shape_json) sizes.push_back(dim.as_int64());
        const auto begin = static_cast<std::size_t>(offsets.at(0).as_int64());
        const auto end = static_cast<std::size_t>(offsets.at(1).as_int64());
        const auto key_view = entry.key();
        const std::string name(key_view.data(), key_view.size());
        if (data_begin + end > mapped.size()) throw std::runtime_error("safetensors 偏移越界：" + name);

        auto options = torch::TensorOptions().dtype(scalar_type_of(dtype)).device(torch::kCPU);
        auto tensor = torch::from_blob(const_cast<unsigned char*>(base) + data_begin + begin, sizes, options);
        out[name] = tensor;
    }
}

} // namespace

struct Wav2Vec2Ctc::Impl {
    MappedFile mapped;   // 张量指向映射内存，必须比 state 活得久
    std::unordered_map<std::string, torch::Tensor> state;
    int vocab = 0;

    const torch::Tensor& w(const std::string& key) const {
        const auto it = state.find(key);
        if (it == state.end()) throw std::runtime_error("缺少权重：" + key);
        return it->second;
    }

    bool has(const std::string& key) const { return state.find(key) != state.end(); }
};

// 在 HF 缓存目录里找可用的 safetensors：优先 model.safetensors，其次 pytorch_model.bin，
// 最后回退到 ../../blobs/*（HF 把真身放在 blobs，快照里是符号链接）
std::string find_weights(const std::string& dir) {
    auto looks_like_safetensors = [](const std::string& path) {
        std::ifstream f(voc::to_path(path), std::ios::binary);
        if (!f) return false;
        unsigned char head[9] = {};
        f.read(reinterpret_cast<char*>(head), 9);
        if (f.gcount() < 9 || head[8] != '{') return false;
        std::uint64_t length = 0;
        for (int i = 7; i >= 0; --i) length = (length << 8) | head[static_cast<std::size_t>(i)];
        return length > 100 && length < (1ull << 32);
    };

    const std::string direct = voc::path_join(dir, "model.safetensors");
    if (looks_like_safetensors(direct)) return direct;
    const std::string bin = voc::path_join(dir, "pytorch_model.bin");
    if (looks_like_safetensors(bin)) return bin;

    const std::string blobs = voc::path_join(voc::path_parent(voc::path_parent(dir)), "blobs");
    if (voc::is_directory(blobs)) {
        for (const auto& entry : voc::list_directory(blobs)) {
            if (entry.directory || entry.size < 100ull * 1024 * 1024) continue;
            if (looks_like_safetensors(entry.path)) return entry.path;
        }
    }
    return {};
}

Wav2Vec2Ctc::Wav2Vec2Ctc() : impl_(std::make_unique<Impl>()) {}
Wav2Vec2Ctc::~Wav2Vec2Ctc() = default;

std::unique_ptr<Wav2Vec2Ctc> Wav2Vec2Ctc::load(const std::string& model_dir, std::string& error) {
    try {
        auto model = std::unique_ptr<Wav2Vec2Ctc>(new Wav2Vec2Ctc());
        const std::string weights = find_weights(model_dir);
        if (weights.empty()) throw std::runtime_error("在模型目录里找不到 safetensors 权重：" + model_dir);
        load_safetensors(weights, model->impl_->mapped, model->impl_->state);
        if (model->impl_->has("lm_head.weight"))
            model->impl_->vocab = static_cast<int>(model->impl_->w("lm_head.weight").size(0));
        else
            throw std::runtime_error("state_dict 里没有 lm_head.weight，可能不是 Wav2Vec2ForCTC");
        return model;
    } catch (const std::exception& e) {
        error = e.what();
        return nullptr;
    }
}

bool load_vocab(const std::string& model_dir, std::vector<std::string>& id_to_token, std::string& error) {
    try {
        std::ifstream f(voc::to_path(voc::path_join(model_dir, "vocab.json")), std::ios::binary);
        if (!f) throw std::runtime_error("找不到 vocab.json");
        std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());

        // 极简解析：只认 "token": id 形式的平铺对象
        std::vector<std::pair<std::string, int>> pairs;
        std::size_t i = 0;
        while ((i = text.find('"', i)) != std::string::npos) {
            const std::size_t key_begin = i + 1;
            std::string key;
            ++i;
            while (i < text.size() && text[i] != '"') {
                if (text[i] == '\\' && i + 1 < text.size()) {
                    const char escaped = text[i + 1];
                    if (escaped == '"' || escaped == '\\') key += escaped;
                    else key += escaped;
                    i += 2;
                } else {
                    key += text[i++];
                }
            }
            if (i >= text.size()) break;
            ++i;
            const std::size_t colon = text.find(':', i);
            if (colon == std::string::npos) break;
            std::size_t value_begin = colon + 1;
            while (value_begin < text.size() && (text[value_begin] == ' ' || text[value_begin] == '\t')) ++value_begin;
            int value = 0;
            bool ok = false;
            while (value_begin < text.size() && text[value_begin] >= '0' && text[value_begin] <= '9') {
                value = value * 10 + (text[value_begin] - '0');
                ++value_begin;
                ok = true;
            }
            if (ok) pairs.emplace_back(key, value);
            i = value_begin;
        }
        if (pairs.empty()) throw std::runtime_error("vocab.json 解析为空");

        int max_id = 0;
        for (const auto& [key, value] : pairs) max_id = std::max(max_id, value);
        id_to_token.assign(static_cast<std::size_t>(max_id) + 1, std::string());
        for (const auto& [key, value] : pairs) id_to_token[static_cast<std::size_t>(value)] = key;
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
}

std::string greedy_decode(const std::vector<float>& log_probs, int frames, int vocab,
                          const std::vector<std::string>& id_to_token) {
    std::string text;
    int previous = -1;
    for (int t = 0; t < frames; ++t) {
        const float* row = log_probs.data() + static_cast<std::size_t>(t) * static_cast<std::size_t>(vocab);
        const int best = static_cast<int>(std::max_element(row, row + vocab) - row);
        if (best != previous && best != 0 && static_cast<std::size_t>(best) < id_to_token.size())
            text += id_to_token[static_cast<std::size_t>(best)];
        previous = best;
    }
    return text;
}

int Wav2Vec2Ctc::vocab_size() const { return impl_->vocab; }

std::string Wav2Vec2Ctc::describe() const {
    std::string out = std::format("参数 {} 个，vocab={}\n", impl_->state.size(), impl_->vocab);
    for (const auto& [key, value] : impl_->state) {
        std::string shape = "[";
        for (int i = 0; i < value.dim(); ++i) {
            if (i) shape += ", ";
            shape += std::to_string(value.size(i));
        }
        shape += "]";
        out += std::format("  {:<62} {}\n", key, shape);
    }
    return out;
}

bool Wav2Vec2Ctc::log_probs(const std::vector<float>& mono_16k, std::vector<float>& out, int& frames,
                            std::string& error) const {
    try {
        const auto& s = impl_->state;
        auto get = [&](const std::string& key) -> torch::Tensor { return impl_->w(key); };

        torch::NoGradGuard no_grad;
        const bool debug = std::getenv("VOCSP_CTC_DEBUG") != nullptr;
        auto trace = [&](const char* stage, const torch::Tensor& t) {
            if (!debug || t.numel() == 0) return;
            const double mn = t.min().item<double>();
            const double mx = t.max().item<double>();
            const double mean = t.mean().item<double>();
            double temporal_std = 0.0;
            if (t.dim() == 3 && t.size(1) > 4) {
                // 各通道沿时间轴的标准差，均值 → 判断"时间信息是否被抹平"
                temporal_std = t.transpose(1, 2).std(-2).mean().item<double>();
            }
            std::println(stderr, "  [{:<22}] shape={} min={:.4f} max={:.4f} mean={:.4f} tstd={:.4f}", stage,
                         t.sizes().vec(), mn, mx, mean, temporal_std);
        };

        // 输入归一化（do_normalize：零均值单位方差）
        auto x = torch::from_blob(const_cast<float*>(mono_16k.data()),
                                  {1, static_cast<int64_t>(mono_16k.size())}, torch::kFloat32)
                     .clone();
        trace("input", x);
        x = (x - x.mean()) / torch::sqrt(x.var() + 1e-7);
        trace("normalized", x);
        x = x.unsqueeze(1);   // [1, 1, T]

        if (debug) {
            trace("w.conv0", get("wav2vec2.feature_extractor.conv_layers.0.conv.weight"));
            trace("w.lm_head", get("lm_head.weight"));
            trace("b.lm_head", get("lm_head.bias"));
            trace("w.pos_g", get("wav2vec2.encoder.pos_conv_embed.conv.weight_g"));
            trace("w.pos_v", get("wav2vec2.encoder.pos_conv_embed.conv.weight_v"));
        }

        // 卷积前端：kernel [10,3,3,3,3,2,2] / stride [5,2,2,2,2,2,2]；第 0 层无 LayerNorm
        const int kernels[7] = {10, 3, 3, 3, 3, 2, 2};
        const int strides[7] = {5, 2, 2, 2, 2, 2, 2};
        for (int i = 0; i < 7; ++i) {
            const std::string base = std::format("wav2vec2.feature_extractor.conv_layers.{}", i);
            x = at::conv1d(x, get(base + ".conv.weight"), get(base + ".conv.bias"), strides[i], 0, 1, 1);
            // feat_extract_norm="layer" 时每一层（含第 0 层）都有 LayerNorm；
            // group 模式才是第 0 层没有 —— 这里按权重是否存在判断更稳
            if (impl_->has(base + ".layer_norm.weight")) {
                auto t = x.transpose(1, 2);
                t = at::layer_norm(t, {kConvDim}, get(base + ".layer_norm.weight"), get(base + ".layer_norm.bias"),
                                   kLnEps);
                x = t.transpose(1, 2);
            }
            x = at::gelu(x);
            if (i == 0 || i == 6) trace(i == 0 ? "conv0" : "conv6", x);
        }
        (void)kernels;

        // 特征投影：注意顺序是 LayerNorm(512) → Linear(512→1024)
        // （feat_extract_norm="layer" 时 HF 的 LayerNorm 建在 conv_dim[-1] 上，不是 hidden_size）
        x = x.transpose(1, 2);
        x = at::layer_norm(x, {kConvDim}, get("wav2vec2.feature_projection.layer_norm.weight"),
                           get("wav2vec2.feature_projection.layer_norm.bias"), kLnEps);
        x = at::linear(x, get("wav2vec2.feature_projection.projection.weight"),
                       get("wav2vec2.feature_projection.projection.bias"));
        trace("feature_projection", x);

        // 位置卷积（weight_norm 需折叠：w = g * v / ||v||）
        // fairseq 是 x + conv(x)（残差）；HF 早期实现是直接替换 —— 两种都用开关试
        const bool pos_add = std::getenv("VOCSP_CTC_POSREPLACE") == nullptr;
        {
            auto hidden = x.transpose(1, 2);   // [1, H, T]
            const auto weight_g = get("wav2vec2.encoder.pos_conv_embed.conv.weight_g");
            const auto weight_v = get("wav2vec2.encoder.pos_conv_embed.conv.weight_v");
            const auto norm = weight_v.norm(2, {1, 2}, true) + 1e-12;
            const auto weight = weight_g * weight_v / norm;
            hidden = at::conv1d(hidden, weight, get("wav2vec2.encoder.pos_conv_embed.conv.bias"), 1, kPosPadding, 1,
                                kPosGroups);
            hidden = hidden.slice(2, 0, hidden.size(2) - 1);   // SamePad：去掉多余的一帧
            hidden = at::gelu(hidden);
            auto positional = hidden.transpose(1, 2);
            x = pos_add ? x + positional : positional;
            trace("pos_conv", x);
        }

        // 24 层 Transformer。两种层序都可能（取决于导出时用的实现）：
        //   stable（pre-LN）：x = res + attn(LN1(x))，x = x + ff(LN2(x))
        //   post  （post-LN）：x = LN1(res + attn(x))，x = LN2(x + ff(x))
        const bool stable_layernorm = std::getenv("VOCSP_CTC_POSTLN") == nullptr;
        const int head_dim = kHidden / kHeads;
        const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
        for (int layer = 0; layer < kLayers; ++layer) {
            const std::string base = std::format("wav2vec2.encoder.layers.{}", layer);

            auto residual = x;
            auto h = stable_layernorm
                         ? at::layer_norm(x, {kHidden}, get(base + ".layer_norm.weight"),
                                          get(base + ".layer_norm.bias"), kLnEps)
                         : x;
            const auto batch = h.size(0);
            const auto seq = h.size(1);
            auto q = at::linear(h, get(base + ".attention.q_proj.weight"), get(base + ".attention.q_proj.bias"))
                         .view({batch, seq, kHeads, head_dim})
                         .transpose(1, 2);
            auto k = at::linear(h, get(base + ".attention.k_proj.weight"), get(base + ".attention.k_proj.bias"))
                         .view({batch, seq, kHeads, head_dim})
                         .transpose(1, 2);
            auto v = at::linear(h, get(base + ".attention.v_proj.weight"), get(base + ".attention.v_proj.bias"))
                         .view({batch, seq, kHeads, head_dim})
                         .transpose(1, 2);
            auto attn = at::softmax(at::matmul(q, k.transpose(-1, -2)) * scale, -1);
            auto ctx = at::matmul(attn, v).transpose(1, 2).contiguous().view({batch, seq, kHidden});
            ctx = at::linear(ctx, get(base + ".attention.out_proj.weight"), get(base + ".attention.out_proj.bias"));
            x = residual + ctx;
            if (!stable_layernorm)
                x = at::layer_norm(x, {kHidden}, get(base + ".layer_norm.weight"),
                                   get(base + ".layer_norm.bias"), kLnEps);

            residual = x;
            h = stable_layernorm
                    ? at::layer_norm(x, {kHidden}, get(base + ".final_layer_norm.weight"),
                                     get(base + ".final_layer_norm.bias"), kLnEps)
                    : x;
            h = at::linear(h, get(base + ".feed_forward.intermediate_dense.weight"),
                           get(base + ".feed_forward.intermediate_dense.bias"));
            h = at::gelu(h);
            h = at::linear(h, get(base + ".feed_forward.output_dense.weight"),
                           get(base + ".feed_forward.output_dense.bias"));
            x = residual + h;
            if (!stable_layernorm)
                x = at::layer_norm(x, {kHidden}, get(base + ".final_layer_norm.weight"),
                                   get(base + ".final_layer_norm.bias"), kLnEps);
            if (layer == 0 || layer == 23) trace(layer == 0 ? "layer0" : "layer23", x);
        }

        if (impl_->has("wav2vec2.encoder.layer_norm.weight"))
            x = at::layer_norm(x, {kHidden}, get("wav2vec2.encoder.layer_norm.weight"),
                               get("wav2vec2.encoder.layer_norm.bias"), kLnEps);

        trace("pre_lm_head", x);
        auto logits = at::linear(x, get("lm_head.weight"), get("lm_head.bias"));
        trace("logits", logits);
        auto lp = at::log_softmax(logits, -1).squeeze(0).to(torch::kCPU).contiguous();

        frames = static_cast<int>(lp.size(0));
        out.resize(static_cast<std::size_t>(frames) * static_cast<std::size_t>(impl_->vocab));
        std::copy(lp.data_ptr<float>(), lp.data_ptr<float>() + out.size(), out.begin());
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
}

} // namespace voc::vocsp