module;
#include <torch/script.h>
#include "../../../../../inference/backends/torch/script.h"
#include <sentencepiece_processor.h>

module tvlib.longcat.text_encoder;
import std;

extern "C++" {
namespace tvlib::detail {
struct TextEncoder::State {
    sentencepiece::SentencePieceProcessor tokenizer;
    std::shared_ptr<torch::jit::Module> model;
};

TextEncoder::TextEncoder() : state_(std::make_shared<State>()) {}

void TextEncoder::load_tokenizer(const std::filesystem::path& models, std::string_view models_dir) {
    if (!state_->tokenizer.Load((models / "umt5_spiece.model").string()).ok())
        throw std::runtime_error("sentencepiece 模型加载失败：" + std::string(models_dir) + "\\umt5_spiece.model");
}

void TextEncoder::load_model(const std::filesystem::path& models) {
    state_->model = std::make_shared<torch::jit::Module>(
        voc::torch_backend::load_script(models / "text_encoder.pt", torch::kCPU));
}

std::int64_t TextEncoder::count_tokens(const std::string& text) const {
    return static_cast<std::int64_t>(state_->tokenizer.EncodeAsIds(text).size());
}

TextTokens TextEncoder::tokenize(const std::string& text, std::int64_t limit) const {
    auto ids = state_->tokenizer.EncodeAsIds(text);
    ids.push_back(1);  // EOS
    const auto total = static_cast<std::int64_t>(ids.size());
    const auto used = std::min(total, limit);

    auto text_ids = torch::zeros({1, limit}, torch::kLong);
    auto text_mask = torch::zeros({1, limit}, torch::kBool);
    auto* id_ptr = text_ids.data_ptr<std::int64_t>();
    auto* mask_ptr = text_mask.data_ptr<bool>();
    for (std::int64_t i = 0; i < used; ++i) {
        id_ptr[i] = ids[static_cast<std::size_t>(i)];
        mask_ptr[i] = true;
    }
    return {std::move(text_ids), std::move(text_mask), torch::tensor({used}, torch::kLong), used, total};
}

at::Tensor TextEncoder::encode(const TextTokens& tokens) const {
    return voc::torch_backend::run_script(*state_->model, "forward", {tokens.ids, tokens.mask})
        .toTensor().contiguous();
}
}
}
