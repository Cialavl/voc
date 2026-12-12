module;
#include <ATen/Tensor.h>

export module tvlib.longcat.text_encoder;
import std;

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
    TextEncoder();
    void load_tokenizer(const std::filesystem::path& models, std::string_view models_dir);
    void load_model(const std::filesystem::path& models);
    std::int64_t count_tokens(const std::string& text) const;
    TextTokens tokenize(const std::string& text, std::int64_t limit) const;
    at::Tensor encode(const TextTokens& tokens) const;

private:
    struct State;
    std::shared_ptr<State> state_;
};
}
}
