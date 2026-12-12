#include <torch/script.h>

#include <windows.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
import std;
import voc.inference.service.detail.runtime_library;
import voc.inference.service.wav2vec2.ctc_align;

import voc.foundation.paths;
import voc.foundation.text;
import voc.foundation.text_blocks;

namespace voc::vocsp {
namespace {

constexpr int kRate = 16000;
constexpr int kWindowSamples = kRate * 10;   // TorchScript 导出时的固定输入长度
constexpr double kFrameSec = 0.02;           // wav2vec2 输出帧率 ≈ 50fps
constexpr int kEnvHop = 160;                 // 能量包络 10ms

// vocab.json 是扁平对象 {"<pad>":0,"a":1,...}；键里可能有转义引号/反斜杠
std::unordered_map<std::string, int> parse_vocab(const std::string& path, std::string& error) {
    std::unordered_map<std::string, int> map;
    std::ifstream f(voc::to_path(path), std::ios::binary);
    if (!f) {
        error = "打不开 vocab.json：" + path;
        return map;
    }
    const std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::size_t i = 0;
    auto skip_ws = [&] {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
    };
    skip_ws();
    if (i >= s.size() || s[i] != '{') {
        error = "vocab.json 格式不符：" + path;
        return map;
    }
    ++i;
    while (i < s.size()) {
        skip_ws();
        if (i < s.size() && s[i] == '}') break;
        if (i >= s.size() || s[i] != '"') {
            ++i;
            continue;
        }
        ++i;
        std::string key;
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < s.size()) {
                ++i;
                key += s[i];
            } else {
                key += s[i];
            }
            ++i;
        }
        ++i;   // 结束引号
        skip_ws();
        if (i < s.size() && s[i] == ':') ++i;
        skip_ws();
        long long value = 0;
        bool negative = false;
        if (i < s.size() && s[i] == '-') {
            negative = true;
            ++i;
        }
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
            value = value * 10 + (s[i] - '0');
            ++i;
        }
        map.emplace(std::move(key), static_cast<int>(negative ? -value : value));
        skip_ws();
        if (i < s.size() && s[i] == ',') ++i;
    }
    if (map.empty()) error = "vocab.json 解析为空：" + path;
    return map;
}

// 标准 CTC Viterbi：把 label 序列对齐到 T 帧
std::vector<int> ctc_viterbi(const float* lp, int T, int V, const std::vector<int>& labels) {
    const int L = static_cast<int>(labels.size());
    const int S = 2 * L + 1;
    std::vector<int> ext(static_cast<std::size_t>(S), 0);
    for (int i = 0; i < L; ++i) ext[static_cast<std::size_t>(2 * i + 1)] = labels[static_cast<std::size_t>(i)];

    const double kNeg = -1e30;
    std::vector<double> alpha(static_cast<std::size_t>(T) * static_cast<std::size_t>(S), kNeg);
    std::vector<signed char> back(static_cast<std::size_t>(T) * static_cast<std::size_t>(S), 0);
    auto lp_at = [&](int t, int id) {
        return static_cast<double>(lp[static_cast<std::size_t>(t) * static_cast<std::size_t>(V) +
                                      static_cast<std::size_t>(id)]);
    };

    alpha[0] = lp_at(0, 0);
    if (S > 1) alpha[1] = lp_at(0, ext[1]);

    for (int t = 1; t < T; ++t) {
        const double* prev = &alpha[static_cast<std::size_t>(t - 1) * static_cast<std::size_t>(S)];
        double* row = &alpha[static_cast<std::size_t>(t) * static_cast<std::size_t>(S)];
        signed char* bk = &back[static_cast<std::size_t>(t) * static_cast<std::size_t>(S)];
        for (int s = 0; s < S; ++s) {
            double best = prev[s];
            signed char bp = 0;
            if (s >= 1 && prev[s - 1] > best) {
                best = prev[s - 1];
                bp = 1;
            }
            if (s >= 2) {
                const int cur = ext[static_cast<std::size_t>(s)];
                const int prev_prev = ext[static_cast<std::size_t>(s - 2)];
                if (cur != 0 && cur != prev_prev && prev[s - 2] > best) {
                    best = prev[s - 2];
                    bp = 2;
                }
            }
            row[s] = best + lp_at(t, ext[static_cast<std::size_t>(s)]);
            bk[s] = bp;
        }
    }

    int s = (S >= 2 && alpha[static_cast<std::size_t>(T - 1) * static_cast<std::size_t>(S) +
                               static_cast<std::size_t>(S - 1)] >=
                        alpha[static_cast<std::size_t>(T - 1) * static_cast<std::size_t>(S) +
                              static_cast<std::size_t>(S - 2)])
                ? S - 1
                : S - 2;
    std::vector<int> path(static_cast<std::size_t>(T), 0);
    for (int t = T - 1; t >= 0; --t) {
        path[static_cast<std::size_t>(t)] = s;
        s -= back[static_cast<std::size_t>(t) * static_cast<std::size_t>(S) + static_cast<std::size_t>(s)];
    }
    return path;
}

// 10ms 能量包络（帧号按绝对时间对齐：帧 f 覆盖 [f*160, f*160+160) 采样）
struct Envelope {
    std::vector<float> db;
    long long first_frame = 0;
};

Envelope build_envelope(const std::vector<float>& audio16k, long long sample_begin, long long sample_end) {
    Envelope env;
    const long long f0 = std::max<long long>(0, sample_begin / kEnvHop);
    const long long f1 = std::min<long long>((static_cast<long long>(audio16k.size()) + kEnvHop - 1) / kEnvHop,
                                             (sample_end + kEnvHop - 1) / kEnvHop);
    env.first_frame = f0;
    env.db.reserve(static_cast<std::size_t>(std::max<long long>(0, f1 - f0)));
    for (long long f = f0; f < f1; ++f) {
        const long long s = std::max<long long>(0, f * kEnvHop);
        const long long e = std::min<long long>(static_cast<long long>(audio16k.size()), (f + 1) * kEnvHop);
        double sum = 0.0;
        for (long long i = s; i < e; ++i) sum += static_cast<double>(audio16k[static_cast<std::size_t>(i)]) *
                                                 static_cast<double>(audio16k[static_cast<std::size_t>(i)]);
        const double rms = std::sqrt(sum / static_cast<double>(std::max<long long>(1, e - s)) + 1e-12);
        env.db.push_back(static_cast<float>(20.0 * std::log10(rms + 1e-9)));
    }
    return env;
}

float frame_db(const Envelope& env, long long frame) {
    const long long idx = frame - env.first_frame;
    if (idx < 0 || idx >= static_cast<long long>(env.db.size())) return -180.0f;
    return env.db[static_cast<std::size_t>(idx)];
}

// 在 raw ± radius 内找「静音段」，取离 raw 最近的静音段的中点。
// 静音判据：低于噪声底 +12dB，且绝对电平不高于 -25 dBFS（防止整窗无静音时误判）。
bool find_silence_midpoint(const Envelope& env, double raw, double radius, double floor_db, double& out_time,
                           double& out_db, double& out_width) {
    if (env.db.empty()) return false;
    const double limit = std::min(floor_db + 12.0, -25.0);
    const long long last_frame = env.first_frame + static_cast<long long>(env.db.size()) - 1;
    const long long f_lo =
        std::max(env.first_frame, static_cast<long long>(std::floor((raw - radius) * 100.0)));
    const long long f_hi = std::min(last_frame, static_cast<long long>(std::ceil((raw + radius) * 100.0)));
    if (f_hi < f_lo) return false;

    struct Run {
        long long a;
        long long b;
    };
    std::vector<Run> runs;
    long long start = -1;
    for (long long f = f_lo; f <= f_hi + 1; ++f) {
        const bool quiet = (f <= f_hi) && (frame_db(env, f) <= limit);
        if (quiet && start < 0) start = f;
        if (!quiet && start >= 0) {
            runs.push_back({start, f - 1});
            start = -1;
        }
    }

    // 打分 = 离 raw 的距离 − 静音段宽度（最多抵 0.3s）：
    // 行间停顿通常比音节间的窄缝宽，所以「更宽」能压过「更近」。
    const Run* best = nullptr;
    double best_score = 1e9;
    for (const auto& run : runs) {
        if ((run.b - run.a + 1) < 4) continue;   // 至少 40ms 才算静音段
        const double t_a = (static_cast<double>(run.a) * kEnvHop + kEnvHop / 2.0) / kRate;
        const double t_b = (static_cast<double>(run.b) * kEnvHop + kEnvHop / 2.0) / kRate;
        const double width = t_b - t_a;
        const double mid_time = (t_a + t_b) * 0.5;
        const double score = std::fabs(mid_time - raw) - std::min(0.30, width);
        if (score < best_score) {
            best_score = score;
            best = &run;
        }
    }
    if (best == nullptr) return false;

    const double t_a = (static_cast<double>(best->a) * kEnvHop + kEnvHop / 2.0) / kRate;
    const double t_b = (static_cast<double>(best->b) * kEnvHop + kEnvHop / 2.0) / kRate;
    out_time = (t_a + t_b) * 0.5;
    out_width = t_b - t_a;
    double lowest = 180.0;
    for (long long f = best->a; f <= best->b; ++f) lowest = std::min<double>(lowest, frame_db(env, f));
    out_db = lowest;
    return true;
}

// 噪声底：窗口包络的 10 分位
double noise_floor(const Envelope& env) {
    if (env.db.empty()) return -180.0;
    std::vector<float> sorted = env.db;
    std::sort(sorted.begin(), sorted.end());
    return sorted[static_cast<std::size_t>(static_cast<double>(sorted.size() - 1) * 0.10)];
}

} // namespace

std::string take_first_chars(std::string_view text, int count) {
    std::string out;
    std::size_t i = 0;
    int n = 0;
    while (i < text.size() && n < count) {
        const std::size_t start = i;
        voc::utf8_next(text, i);
        out.append(text.substr(start, i - start));
        ++n;
    }
    return out;
}

std::string take_last_chars(std::string_view text, int count) {
    std::vector<std::pair<std::size_t, std::size_t>> cps;
    std::size_t i = 0;
    while (i < text.size()) {
        const std::size_t start = i;
        voc::utf8_next(text, i);
        cps.emplace_back(start, i);
    }
    const int n = std::min<int>(count, static_cast<int>(cps.size()));
    std::string out;
    for (int k = static_cast<int>(cps.size()) - n; k < static_cast<int>(cps.size()); ++k) {
        if (k < 0) continue;
        out.append(text.substr(cps[static_cast<std::size_t>(k)].first,
                               cps[static_cast<std::size_t>(k)].second - cps[static_cast<std::size_t>(k)].first));
    }
    return out;
}

// GPU CTC uses the same runtime selection as GSV synthesis.
using GsvCtcCreateFn = void* (*)(const char*, char*, int);
using GsvCtcForwardFn = int (*)(void*, const float*, int, float*, int, int*, int*, char*, int);
using GsvCtcDestroyFn = void (*)(void*);

struct GpuCtcApi {
    gpu::RuntimeLibrary library;
    void* handle = nullptr;
    GsvCtcForwardFn forward = nullptr;
    GsvCtcDestroyFn destroy = nullptr;

    ~GpuCtcApi() {
        if (handle && destroy) destroy(handle);
    }
};

std::unique_ptr<GpuCtcApi> load_gpu_ctc(const std::string& model_path, std::string& error) {
    const auto engine = gpu::installed_module(gpu::engine_filename(VOC_INFERENCE_GSV));
    for (const auto& candidate : {gpu::override_file(L"GSV_GPU_DLL"),
                                  engine,
                                  gpu::installed_module(L"gsv_gpu.dll"),
                                  std::filesystem::path(L"gsv_gpu.dll")}) {
        auto library = candidate == engine ? gpu::RuntimeLibrary::open_engine(VOC_INFERENCE_GSV)
                                           : gpu::RuntimeLibrary::open(candidate);
        const auto create = library.symbol<GsvCtcCreateFn>("gsv_ctc_create");
        const auto forward = library.symbol<GsvCtcForwardFn>("gsv_ctc_forward");
        const auto destroy = library.symbol<GsvCtcDestroyFn>("gsv_ctc_destroy");
        if (!create || !forward || !destroy || !library.pin_for_process()) continue;

        auto api = std::make_unique<GpuCtcApi>();
        char message[1024] = {};
        api->handle = create(model_path.c_str(), message, static_cast<int>(sizeof(message)));
        if (!api->handle) {
            error = message;
            return nullptr;
        }
        api->library = std::move(library);
        api->forward = forward;
        api->destroy = destroy;
        return api;
    }
    error = "GPU 模块未提供 CTC 对齐能力";
    return nullptr;
}

struct CtcAligner::Impl {
    CtcAlignOptions options;
    std::shared_ptr<torch::jit::Module> module;
    std::unordered_map<std::string, int> vocab;
    std::unique_ptr<GpuCtcApi> gpu;

    torch::Tensor forward_logits(const std::vector<float>& segment) const {
        if (gpu && gpu->handle != nullptr && gpu->forward != nullptr) {
            static thread_local std::vector<float> buffer;
            if (buffer.size() < 4'000'000) buffer.resize(4'000'000);
            int frames = 0;
            int vocab_size = 0;
            char message[8192] = {};
            int count = gpu->forward(gpu->handle, segment.data(), static_cast<int>(segment.size()),
                                     buffer.data(), static_cast<int>(buffer.size()), &frames, &vocab_size,
                                     message, static_cast<int>(sizeof(message)));
            if (count == -3 && frames > 0 && vocab_size > 0) {
                buffer.resize(static_cast<std::size_t>(frames) * static_cast<std::size_t>(vocab_size));
                count = gpu->forward(gpu->handle, segment.data(), static_cast<int>(segment.size()),
                                     buffer.data(), static_cast<int>(buffer.size()), &frames, &vocab_size,
                                     message, static_cast<int>(sizeof(message)));
            }
            if (count >= 0 && frames > 0 && vocab_size > 0) {
                return torch::from_blob(buffer.data(), {1, frames, vocab_size}, torch::kFloat32).clone();
            }
            return {};
        }
        if (!module) return {};
        torch::NoGradGuard no_grad;
        auto input = torch::from_blob(const_cast<float*>(segment.data()), {1, static_cast<std::int64_t>(segment.size())},
                                      torch::kFloat32).clone();
        return module->forward({input}).toTensor();
    }
};

CtcAligner::CtcAligner() : impl_(std::make_unique<Impl>()) {}
CtcAligner::~CtcAligner() = default;

std::unique_ptr<CtcAligner> CtcAligner::load(const CtcAlignOptions& options, std::string& error) {
    auto self = std::unique_ptr<CtcAligner>(new CtcAligner());
    self->impl_->options = options;
    self->impl_->vocab = parse_vocab(options.vocab_path, error);
    if (self->impl_->vocab.empty()) return nullptr;
    std::string gpu_error;
    self->impl_->gpu = load_gpu_ctc(options.model_path, gpu_error);
    if (!self->impl_->gpu) {
        try {
            self->impl_->module = std::make_shared<torch::jit::Module>(torch::jit::load(options.model_path));
            self->impl_->module->eval();
        } catch (const std::exception& e) {
            error = std::string("TorchScript 加载失败：") + e.what();
            return nullptr;
        }
    }
    return self;
}

bool CtcAligner::using_gpu() const { return impl_->gpu != nullptr; }

std::string CtcAligner::describe() const {
    return std::format("CTC 对齐模型：{}（vocab {}，窗口 ±{:.1f}s）", impl_->options.model_path,
                       impl_->vocab.size(), impl_->options.window);
}

std::vector<CtcSpan> CtcAligner::align_sequence(std::span<const std::string> lines,
                                                 std::span<const float> audio, double begin, double end,
                                                 std::stop_token stop) const {
    if (lines.empty() || audio.empty() || !std::isfinite(begin) || !std::isfinite(end) ||
        begin < 0 || end <= begin || end - begin > 60 || begin >= double(audio.size()) / kRate) return {};
    constexpr int hop = 320;  // 20 ms
    constexpr int context = kRate;
    constexpr int stride = kWindowSamples - 2 * context;
    const auto first = std::llround(begin * kRate);
    const auto last = std::min<long long>(audio.size(), std::llround(end * kRate));
    const int frames = static_cast<int>((last - first) / hop);
    if (frames <= 0) return {};

    // 只存空白和原文用到的列。局部重对齐的内存上界与整轨长度无关。
    std::vector<int> columns{0}, labels;
    std::vector<std::size_t> offsets{0};
    for (const auto& line : lines) {
        const auto clean = clean_for_match(line);
        for (std::size_t pos = 0; pos < clean.size();) {
            const auto a = pos;
            voc::utf8_next(clean, pos);
            const auto it = impl_->vocab.find(clean.substr(a, pos - a));
            if (it == impl_->vocab.end() || it->second <= 0) continue;
            const auto found = std::ranges::find(columns, it->second);
            labels.push_back(static_cast<int>(found - columns.begin()));
            if (found == columns.end()) columns.push_back(it->second);
            if (labels.size() > 384) return {};
        }
        if (labels.size() == offsets.back()) return {};
        offsets.push_back(labels.size());
    }
    if (labels.size() > static_cast<std::size_t>(frames)) return {};
    const int width = static_cast<int>(columns.size());
    std::vector<float> scores;
    scores.reserve(frames * width);
    std::vector<int> strongest;
    // 10 秒模型每次只用中间 8 秒的输出，左右 1 秒作为上下文，拼接处不重复计帧。
    for (auto base = first; base < last && static_cast<int>(strongest.size()) < frames; base += stride) {
        if (stop.stop_requested()) return {};
        const auto start = base - context;
        const auto src = std::max(0LL, start);
        const auto finish = std::min<long long>(start + kWindowSamples, audio.size());
        std::vector<float> clip(kWindowSamples);
        std::copy(audio.begin() + src, audio.begin() + finish, clip.begin() + (src - start));
        auto logits = impl_->forward_logits(clip);
        if (!logits.defined() || logits.dim() != 3 || logits.size(1) < (stride + context) / hop ||
            logits.size(2) <= std::ranges::max(columns)) return {};
        logits = logits.contiguous();
        const auto* data = logits.data_ptr<float>();
        for (int t = context / hop; t < (stride + context) / hop && static_cast<int>(strongest.size()) < frames; ++t) {
            const auto* row = data + t * logits.size(2);
            // 每条路径在每一帧恰好取一个值，log_softmax 的按帧常量不影响最优路径。
            for (int id : columns) scores.push_back(row[id]);
            strongest.push_back(static_cast<int>(std::max_element(row, row + logits.size(2)) - row));
        }
    }
    const auto path = ctc_viterbi(scores.data(), frames, width, labels);
    std::vector<int> starts(labels.size(), frames), ends(labels.size(), -1);
    std::vector<bool> supported(labels.size());
    for (int t = 0; t < frames; ++t) {
        if (path[t] % 2 == 0) continue;
        const int i = path[t] / 2;
        starts[i] = std::min(t, starts[i]);
        ends[i] = t + 1;
        if (strongest[t] == columns[labels[i]]) supported[i] = true;
    }
    if (std::ranges::contains(ends, -1)) return {};
    std::vector<CtcSpan> result;
    for (std::size_t i = 0; i < lines.size(); ++i) {
        const auto a = offsets[i], b = offsets[i + 1];
        CtcSpan span;
        span.ok = true;
        span.begin = double(first + starts[a] * hop) / kRate;
        span.end = double(first + ends[b - 1] * hop) / kRate;
        span.labels = static_cast<int>(b - a);
        span.supported = static_cast<int>(std::count(supported.begin() + a, supported.begin() + b, true));
        result.push_back(span);
    }
    return result;
}

CtcSpan CtcAligner::align_span(std::string_view text, const std::vector<float>& audio16k,
                              double window_begin) const {
    CtcSpan out;
    if (audio16k.empty()) return out;

    const std::string head = take_first_chars(clean_for_match(text), 40);   // 10s 窗口约容 40 字
    std::vector<int> labels;
    std::size_t i = 0;
    while (i < head.size()) {
        const std::size_t start = i;
        voc::utf8_next(head, i);
        const auto it = impl_->vocab.find(head.substr(start, i - start));
        if (it != impl_->vocab.end()) labels.push_back(it->second);
    }
    if (labels.empty()) return out;

    const auto want_start = static_cast<long long>(std::llround(window_begin * kRate));
    const long long pad = want_start < 0 ? -want_start : 0;
    const long long src_start = std::max<long long>(0, want_start);
    const long long copy_count = std::min<long long>(static_cast<long long>(kWindowSamples) - pad,
                                                     static_cast<long long>(audio16k.size()) - src_start);
    if (copy_count <= 0) return out;

    std::vector<float> segment(static_cast<std::size_t>(kWindowSamples), 0.0f);
    std::copy(audio16k.begin() + src_start, audio16k.begin() + src_start + copy_count, segment.begin() + pad);

    auto logits = impl_->forward_logits(segment);
    if (!logits.defined() || logits.numel() == 0) return out;
    auto log_probs = torch::log_softmax(logits, -1).contiguous();
    const int frames = static_cast<int>(log_probs.size(1));
    const int vocab_size = static_cast<int>(log_probs.size(2));

    const auto path = ctc_viterbi(log_probs.data_ptr<float>(), frames, vocab_size, labels);
    const int last_state = 2 * static_cast<int>(labels.size()) - 1;
    int first_frame = -1;
    int last_frame = -1;
    for (int t = 0; t < frames; ++t) {
        if (first_frame < 0 && path[static_cast<std::size_t>(t)] == 1) first_frame = t;
        if (path[static_cast<std::size_t>(t)] == last_state) last_frame = t;
    }
    if (first_frame < 0 || last_frame < 0 || last_frame < first_frame) return out;

    out.begin = window_begin + static_cast<double>(first_frame) * kFrameSec;
    out.end = window_begin + static_cast<double>(last_frame + 1) * kFrameSec;
    out.labels = static_cast<int>(labels.size());
    out.ok = true;
    return out;
}

CtcBoundary CtcAligner::refine_boundary(std::string_view tail, std::string_view head,
                                        const std::vector<float>& audio16k, double cut) const {
    CtcBoundary out;
    if (audio16k.empty()) return out;

    const std::string tail_clean = take_last_chars(clean_for_match(tail), impl_->options.tail_chars);
    const std::string head_clean = take_first_chars(clean_for_match(head), impl_->options.head_chars);

    std::vector<int> labels;
    auto push_ids = [&](const std::string& s, int* count) {
        std::size_t i = 0;
        int n = 0;
        while (i < s.size()) {
            const std::size_t start = i;
            voc::utf8_next(s, i);
            const std::string ch = s.substr(start, i - start);
            const auto it = impl_->vocab.find(ch);
            if (it != impl_->vocab.end()) {
                labels.push_back(it->second);
                ++n;
            }
        }
        if (count != nullptr) *count = n;
    };
    int tail_labels = 0;
    push_ids(tail_clean, &tail_labels);
    push_ids(head_clean, nullptr);
    if (tail_labels == 0 || static_cast<int>(labels.size()) == tail_labels) return out;

    // 10s 固定窗口：窗口起点 = cut - 5s（越界补零）
    const double window_start = cut - impl_->options.window;
    const auto want_start = static_cast<long long>(std::llround(window_start * kRate));
    const long long pad = want_start < 0 ? -want_start : 0;
    const long long src_start = std::max<long long>(0, want_start);
    const long long copy_count =
        std::min<long long>(static_cast<long long>(kWindowSamples) - pad,
                            static_cast<long long>(audio16k.size()) - src_start);
    if (copy_count <= 0) return out;

    std::vector<float> segment(static_cast<std::size_t>(kWindowSamples), 0.0f);
    std::copy(audio16k.begin() + src_start, audio16k.begin() + src_start + copy_count,
              segment.begin() + pad);

    auto logits = impl_->forward_logits(segment);
    if (!logits.defined() || logits.numel() == 0) return out;
    auto log_probs = torch::log_softmax(logits, -1).contiguous();
    const int frames = static_cast<int>(log_probs.size(1));
    const int vocab_size = static_cast<int>(log_probs.size(2));

    const auto path = ctc_viterbi(log_probs.data_ptr<float>(), frames, vocab_size, labels);

    const int last_tail_state = 2 * tail_labels - 1;
    const int first_head_state = 2 * tail_labels + 1;
    const int blank_state = 2 * tail_labels;
    int tail_last_frame = -1;
    int head_first_frame = -1;
    for (int t = 0; t < frames; ++t) {
        if (path[static_cast<std::size_t>(t)] == last_tail_state) tail_last_frame = t;
        if (head_first_frame < 0 && path[static_cast<std::size_t>(t)] == first_head_state) head_first_frame = t;
    }
    if (tail_last_frame < 0 || head_first_frame < 0) return out;

    std::vector<int> blanks;
    for (int t = tail_last_frame + 1; t < head_first_frame; ++t)
        if (path[static_cast<std::size_t>(t)] == blank_state) blanks.push_back(t);

    double raw = 0.0;
    if (blanks.size() >= 2) {
        raw = window_start +
              ((static_cast<double>(blanks.front()) + static_cast<double>(blanks.back()) + 1.0) * 0.5) * kFrameSec;
    } else {
        raw = window_start +
              ((static_cast<double>(tail_last_frame + 1) + static_cast<double>(head_first_frame)) * 0.5) * kFrameSec;
    }

    // 10s 窗口的能量包络（绝对时间帧）
    const long long win_begin = static_cast<long long>(std::max(0.0, window_start) * kRate);
    const long long win_end =
        static_cast<long long>(std::min<double>(static_cast<double>(audio16k.size()), (window_start + 10.0) * kRate));
    const Envelope env = build_envelope(audio16k, win_begin, win_end);

    out.raw = raw;
    const double floor_db = noise_floor(env);
    out.noise_floor_db = floor_db;

    // 两段式：先在 ±snap_radius 内找最近静音段；找不到再扩大到 ±0.6s（说明 CTC 落了点在语音上）
    double snapped_time = raw;
    double snapped_db = -180.0;
    double silence_width = 0.0;
    bool found = find_silence_midpoint(env, raw, impl_->options.snap_radius, floor_db, snapped_time, snapped_db,
                                       silence_width);
    if (!found) {
        found = find_silence_midpoint(env, raw, 0.60, floor_db, snapped_time, snapped_db, silence_width);
        out.snapped_edge = found;
    } else {
        out.snapped_edge = std::fabs(snapped_time - raw) > 0.12;
    }
    if (found) {
        out.snapped = snapped_time;
        out.cut_db = snapped_db;
        out.silence_width = silence_width;
    } else {
        // 附近确实没有静音（比如整段叠 BGM）→ 回退到 v5 粗切点
        out.fallback = true;
        out.snapped = cut;
        out.cut_db = snapped_db;
    }
    out.tail_labels = tail_labels;
    out.head_labels = static_cast<int>(labels.size()) - tail_labels;
    out.ok = true;
    return out;
}

} // namespace voc::vocsp
