#include "lib/inference/models/silero_vad/vad.h"

#include "lib/foundation/paths/fsutil.h"

#include <torch/script.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <stdexcept>

namespace voc::vocsp {
namespace {

constexpr int kWindow = 512;   // Silero v5 要求 16k 下每窗 512 采样
constexpr int kRate = 16000;


} // namespace

struct SileroVad::Impl {
    torch::jit::Module model;
};

SileroVad::SileroVad(const std::string& model_path) : impl_(std::make_unique<Impl>()) {
    std::ifstream model_file(voc::to_path(model_path), std::ios::binary);
    if (!model_file) throw std::runtime_error("无法读取 Silero VAD 权重：" + model_path);
    impl_->model = torch::jit::load(model_file, torch::kCPU);
    impl_->model.eval();
}

SileroVad::~SileroVad() = default;

bool SileroVad::probabilities(const std::vector<float>& mono_16k, std::vector<float>& probs,
                              std::stop_token stop) {
    if (mono_16k.empty()) throw std::invalid_argument("音频为空");
    auto& model = impl_->model;
    const torch::NoGradGuard no_grad;
    if (model.find_method("reset_states")) model.run_method("reset_states");
    const auto windows = mono_16k.size() / kWindow;
    probs.resize(windows);
    std::vector<float> buffer(kWindow);
    const auto sr = torch::jit::IValue(static_cast<int64_t>(kRate));
    for (std::size_t i = 0; i < windows; ++i) {
        if (stop.stop_requested()) return false;
        std::copy_n(mono_16k.data() + i * kWindow, kWindow, buffer.data());
        auto chunk = torch::from_blob(buffer.data(), {1, kWindow}, torch::kFloat32).clone();
        probs[i] = model.forward({chunk, sr}).toTensor().item<float>();
    }
    return true;
}

bool silero_speech_probs(const std::string& model_path, const std::vector<float>& mono_16k,
                         std::vector<float>& probs, std::string& error) {
    try {
        if (mono_16k.empty()) {
            error = "音频为空";
            return false;
        }
        return SileroVad(model_path).probabilities(mono_16k, probs);
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
}

std::vector<SpeechIsland> islands_from_probs(const std::vector<float>& probs, const VadOptions& options) {
    std::vector<SpeechIsland> raw;
    if (probs.empty()) return raw;

    const double window_seconds = static_cast<double>(kWindow) / kRate;
    bool in_speech = false;
    double start = 0.0;
    for (std::size_t i = 0; i < probs.size(); ++i) {
        const double t = static_cast<double>(i + 1) * window_seconds;
        if (!in_speech && probs[i] >= options.threshold_on) {
            in_speech = true;
            start = static_cast<double>(i) * window_seconds;
        } else if (in_speech && probs[i] < options.threshold_off) {
            in_speech = false;
            raw.push_back({start, t});
        }
    }
    if (in_speech) raw.push_back({start, static_cast<double>(probs.size()) * window_seconds});

    // 合并短间隔
    std::vector<SpeechIsland> merged;
    for (const auto& island : raw) {
        if (!merged.empty() && island.start - merged.back().end <= options.min_gap) {
            merged.back().end = island.end;
        } else {
            merged.push_back(island);
        }
    }

    std::vector<SpeechIsland> out;
    for (auto island : merged) {
        if (island.duration() < options.min_speech) continue;
        island.start = std::max(0.0, island.start - options.padding);
        island.end += options.padding;
        out.push_back(island);
    }
    return out;
}

std::vector<SpeechIsland> islands_from_energy(const std::vector<float>& frames, const VadOptions& options) {
    std::vector<SpeechIsland> out;
    if (frames.empty()) return out;

    float peak = 0.0f;
    for (const float v : frames) peak = std::max(peak, v);
    if (peak <= 1e-9f) return out;
    const float threshold = peak * 0.05f;

    constexpr double kFrame = 0.01;
    const int merge_gap = static_cast<int>(options.min_gap / kFrame);
    int run_start = -1;
    int run_end = -1;
    int silent = 0;
    auto flush = [&] {
        if (run_start < 0) return;
        const double start = static_cast<double>(run_start) * kFrame;
        const double end = (static_cast<double>(run_end) + 1.0) * kFrame;
        if (end - start >= options.min_speech) out.push_back({start, end});
    };

    for (int i = 0; i < static_cast<int>(frames.size()); ++i) {
        if (frames[static_cast<std::size_t>(i)] >= threshold) {
            if (run_start < 0) run_start = i;
            run_end = i;
            silent = 0;
        } else if (run_start >= 0) {
            if (++silent >= std::max(1, merge_gap)) {
                flush();
                run_start = run_end = -1;
                silent = 0;
            }
        }
    }
    flush();
    return out;
}

} // namespace voc::vocsp
