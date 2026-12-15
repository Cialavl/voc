module;
#include <torch/script.h>
#include "../../../inference/backends/torch/script.h"

#include <cmath>
#include <cstdlib>
module voc.models.silero_vad.vad;
import std;

import voc.foundation.paths;

extern "C++" {
namespace voc::vocsp {
namespace {

constexpr int kWindow = 512;   // Silero v5 要求 16k 下每窗 512 采样
constexpr int kRate = 16000;

} // namespace

struct SileroVad::Impl {
    torch::jit::Module model;
    torch::Device device{torch::kCPU};
};

SileroVad::SileroVad(const std::string& model_path, bool cuda) : impl_(std::make_unique<Impl>()) {
    if (cuda) impl_->device = torch::Device(torch::kCUDA);
    impl_->model = torch_backend::load_script(voc::to_path(model_path), impl_->device);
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
    if (!windows) return true;
    auto audio = torch::from_blob(const_cast<float*>(mono_16k.data()),
        {static_cast<int64_t>(windows), kWindow}, torch::kFloat32).to(impl_->device, torch::kFloat32, false, true);
    auto output = torch::empty({static_cast<int64_t>(windows)}, audio.options());
    const auto sr = torch::jit::IValue(static_cast<int64_t>(kRate));
    for (std::size_t i = 0; i < windows; ++i) {
        if (stop.stop_requested()) return false;
        auto chunk = audio.narrow(0, static_cast<int64_t>(i), 1);
        const auto score = torch_backend::run_script(model, "forward", {chunk, sr}).toTensor();
        output.select(0, static_cast<int64_t>(i)).copy_(score.reshape({}));
    }
    const auto host = output.cpu().contiguous();
    std::copy_n(host.data_ptr<float>(), windows, probs.data());
    return true;
}

} // namespace voc::vocsp
} // extern "C++"
