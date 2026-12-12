module;
#include <llama.h>

module voc.inference.backends.llama_cpp.session;
import std;
import voc.inference.backends.ggml.cpu_graph;

namespace voc::llama_cpp {
struct Session::State {
    ggml::Stop stop;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model{nullptr, llama_model_free};
    std::unique_ptr<llama_context, decltype(&llama_free)> context{nullptr, llama_free};
    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler{nullptr, llama_sampler_free};
    int past = 0;
    bool has_logits = false;

    void decode(int count, Token *tokens, float *embeddings, bool last_logits) {
        if (count == 0) return;
        stop.check();
        if (std::cmp_greater(count, llama_n_ctx(context.get()) - past))
            throw std::length_error("llama.cpp 输入超过上下文长度");
        std::vector<llama_pos> positions(count);
        std::iota(positions.begin(), positions.end(), past);
        std::vector<int32_t> sequence_counts(count, 1);
        llama_seq_id sequence = 0;
        std::vector<llama_seq_id *> sequences(count, &sequence);
        std::vector<int8_t> logits(count, 0);
        logits.back() = last_logits;
        llama_batch batch{count, tokens, embeddings, positions.data(), sequence_counts.data(),
                          sequences.data(), logits.data()};
        const int status = llama_decode(context.get(), batch);
        stop.check();
        if (status != 0) throw std::runtime_error("llama.cpp 解码失败");
        past += count;
        has_logits = last_logits;
    }
};

Session::Session(const std::filesystem::path &weights, int context_size, ggml::Execution stop)
    : state_(std::make_unique<State>()) {
    if (context_size <= 0) throw std::invalid_argument("llama.cpp 上下文长度无效");
    ggml::initialize();
    auto &state = *state_;
    state.stop = stop;
    stop.check();
    auto loading = llama_model_default_params();
    // Use the same device for the encoder and Qwen, including on multi-GPU machines.
    ggml_backend_dev_t devices[]{stop.gpu ? ggml_backend_get_device(ggml::native_device(*stop.gpu)) : nullptr, nullptr};
    loading.devices = devices;
    loading.split_mode = LLAMA_SPLIT_MODE_NONE;
    loading.n_gpu_layers = stop.gpu ? std::numeric_limits<int>::max() : 0;
    loading.progress_callback = [](float, void *user) { return !ggml::Stop::poll(user); };
    loading.progress_callback_user_data = &state.stop;
    const auto path = weights.u8string();
    state.model.reset(llama_model_load_from_file(reinterpret_cast<const char *>(path.c_str()), loading));
    stop.check();
    if (!state.model) throw std::runtime_error("llama.cpp 无法加载语言模型");
    auto params = llama_context_default_params();
    params.n_ctx = params.n_batch = params.n_ubatch = context_size;
    if (stop.gpu) params.n_ubatch = std::min(params.n_batch, 512u);
    params.abort_callback = ggml::Stop::poll;
    params.abort_callback_data = &state.stop;
    state.context.reset(llama_init_from_model(state.model.get(), params));
    if (!state.context) throw std::runtime_error("llama.cpp 无法创建解码上下文");
    state.sampler.reset(llama_sampler_init_greedy());
    if (!state.sampler) throw std::bad_alloc();
}
Session::~Session() = default;

int Session::embedding_size() const {
    return llama_model_n_embd_inp(state_->model.get());
}
std::vector<Token> Session::tokenize(std::string_view text, bool add_special, bool parse_special) const {
    if (!std::in_range<int32_t>(text.size())) throw std::length_error("llama.cpp 文本过长");
    const auto *vocab = llama_model_get_vocab(state_->model.get());
    const auto size = static_cast<int32_t>(text.size());
    const auto needed = llama_tokenize(vocab, text.data(), size, nullptr, 0, add_special, parse_special);
    if (needed == 0) return {};
    if (needed > 0 || needed == std::numeric_limits<int32_t>::min())
        throw std::runtime_error("llama.cpp 无法计算词元数");
    std::vector<Token> result(-needed);
    if (llama_tokenize(vocab, text.data(), size, result.data(), -needed, add_special, parse_special) != -needed)
        throw std::runtime_error("llama.cpp 分词失败");
    return result;
}
void Session::reset() {
    llama_memory_clear(llama_get_memory(state_->context.get()), true);
    llama_sampler_reset(state_->sampler.get());
    state_->past = 0;
    state_->has_logits = false;
}
void Session::decode_tokens(std::span<Token> tokens, bool last_logits) {
    if (!std::in_range<int>(tokens.size())) throw std::length_error("llama.cpp 词元序列过长");
    state_->decode(static_cast<int>(tokens.size()), tokens.data(), nullptr, last_logits);
}
void Session::decode_embeddings(std::span<float> embeddings, bool last_logits) {
    const int depth = embedding_size();
    if (depth <= 0 || embeddings.size() % depth || !std::in_range<int>(embeddings.size() / depth))
        throw std::invalid_argument("llama.cpp 嵌入维度无效");
    state_->decode(static_cast<int>(embeddings.size() / depth), nullptr, embeddings.data(), last_logits);
}
std::string Session::generate_greedy(int max_tokens) {
    if (!state_->has_logits) throw std::logic_error("llama.cpp 生成需要最后一个输入位置的 logits");
    const auto *vocab = llama_model_get_vocab(state_->model.get());
    std::string text;
    for (int i = 0; i < max_tokens; ++i) {
        state_->stop.check();
        Token token = llama_sampler_sample(state_->sampler.get(), state_->context.get(), -1);
        if (llama_vocab_is_eog(vocab, token)) break;
        char buffer[256];
        const int size = llama_token_to_piece(vocab, token, buffer, sizeof(buffer), 0, true);
        if (size >= 0) {
            text.append(buffer, size);
        } else {
            std::string piece(-size, '\0');
            if (llama_token_to_piece(vocab, token, piece.data(), -size, 0, true) != -size)
                throw std::runtime_error("llama.cpp 词元解码失败");
            text += piece;
        }
        state_->decode(1, &token, nullptr, true);
    }
    return text;
}
} // namespace voc::llama_cpp
