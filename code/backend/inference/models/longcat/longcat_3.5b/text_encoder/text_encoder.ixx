module;
#include <ATen/Tensor.h>
#include <sentencepiece_processor.h>

export module tvlib.longcat.text_encoder;
import std;

extern "C++" { namespace torch::jit { struct Module; } }

export extern "C++" {
namespace tvlib::detail {
struct TextTokens {
    at::Tensor ids;
    at::Tensor mask;
    at::Tensor length;
    std::int64_t used = 0;
    std::int64_t total = 0;
};

class TextEncoder {
public:
    void load_tokenizer(const std::filesystem::path& models, std::string_view models_dir);
    void load_model(const std::filesystem::path& models);
    std::int64_t count_tokens(const std::string& text) const;
    TextTokens tokenize(const std::string& text, std::int64_t limit) const;
    at::Tensor encode(const TextTokens& tokens) const;

private:
    sentencepiece::SentencePieceProcessor tokenizer_;
    std::shared_ptr<torch::jit::Module> model_;
};
}
}
