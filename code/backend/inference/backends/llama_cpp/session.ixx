export module voc.inference.backends.llama_cpp.session;
import std;
import voc.inference.backends.ggml.cpu_graph;

export namespace voc::llama_cpp {
using Token = std::int32_t;

class Session {
public:
    Session(const std::filesystem::path &weights, int context_size, ggml::Execution stop);
    ~Session();

    int embedding_size() const;
    std::vector<Token> tokenize(std::string_view text, bool add_special, bool parse_special) const;
    void reset();
    void decode_tokens(std::span<Token> tokens, bool last_logits);
    void decode_embeddings(std::span<float> embeddings, bool last_logits);
    std::string generate_greedy(int max_tokens);

private:
    struct State;
    std::unique_ptr<State> state_;
};
}
