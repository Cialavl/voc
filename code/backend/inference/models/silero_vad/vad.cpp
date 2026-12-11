module;
#include <torch/script.h>

#include <cmath>
#include <cstdlib>
module voc.models.silero_vad.vad;
import std;
import voc.inference.backends.torch.script;

import voc.foundation.paths;

extern "C++" {
namespace voc::vocsp {
namespace {

constexpr int kWindow = 512;   // Silero v5 要求 16k 下每窗 512 采样
constexpr int kRate = 16000;

} // namespace

struct SileroVad::Impl {
    torch::jit::Module model;
};

SileroVad::SileroVad(const std::string& model_path) : impl_(std::make_unique<Impl>()) {
    impl_->model = torch_backend::load_script(voc::to_path(model_path), torch::kCPU);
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
        probs[i] = torch_backend::run_script(model, "forward", {chunk, sr}).toTensor().item<float>();
    }
    return true;
}

} // namespace voc::vocsp
} // extern "C++"
