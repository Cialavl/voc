module;
#include <torch/script.h>

module voc.models.wav2vec2.ctc;
import std;

namespace voc::ctc {
namespace {
Scores scores(torch::Tensor tensor) {
    if (tensor.dim() != 3 || tensor.size(0) != 1) return {};
    auto host = std::make_shared<torch::Tensor>(tensor.cpu().contiguous());
    return {std::shared_ptr<const float>(host, host->data_ptr<float>()),
            static_cast<int>(host->size(1)), static_cast<int>(host->size(2))};
}
}

struct Model::State {
    torch::jit::Module module;
    bool cuda;
};

Model::Model(const std::string& path, bool cuda)
    : state_(std::make_unique<State>(torch::jit::load(path), cuda)) {
    if (cuda) state_->module.to(torch::kCUDA);
    state_->module.eval();
}

Model::~Model() = default;

Scores Model::forward(std::span<const float> samples) const {
    torch::NoGradGuard no_grad;
    auto input = torch::from_blob(const_cast<float*>(samples.data()),
        {1, static_cast<std::int64_t>(samples.size())}, torch::kFloat32).clone();
    if (state_->cuda) input = input.to(torch::kCUDA);
    return scores(state_->module.forward({input}).toTensor());
}

Scores copy_logits(std::span<const float> data, int frames, int vocab) {
    if (frames <= 0 || vocab <= 0 || data.size() < static_cast<std::size_t>(frames) * vocab) return {};
    return scores(torch::from_blob(const_cast<float*>(data.data()), {1, frames, vocab}, torch::kFloat32).clone());
}

Scores log_probabilities(const Scores& logits) {
    if (!logits) return {};
    const auto view = torch::from_blob(const_cast<float*>(logits.data.get()),
                                      {1, logits.frames, logits.vocab}, torch::kFloat32);
    return scores(torch::log_softmax(view, -1));
}
}
