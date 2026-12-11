module;
#include <ggml.h>
#include <ggml-backend.h>
#include <gguf.h>

export module voc.inference.backends.ggml.cpu_graph;
import std;

export namespace voc::ggml {
struct Cancelled {};
struct Stop {
    bool (*test)(void *) = nullptr;
    void *user = nullptr;
    bool requested() const noexcept { return test && test(user); }
    void check() const {
        if (requested())
            throw Cancelled{};
    }
    static bool poll(void *context) { return static_cast<Stop *>(context)->requested(); }
};
using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
Context graph_context();
struct Weights {
    Context tensors{nullptr, ggml_free};
    std::unique_ptr<gguf_context, decltype(&gguf_free)> metadata{nullptr, gguf_free};
    explicit Weights(const std::filesystem::path &file);
    ggml_tensor *g(const std::string &key) const;
    const float *floats(const std::string &key, std::size_t count) const;
    bool has(const std::string &key) const;
    int integer(const char *key, int fallback) const;
    float real(const char *key, float fallback) const;
};
ggml_tensor *linear(ggml_context *, ggml_tensor *weight, ggml_tensor *bias, ggml_tensor *input);
ggml_tensor *layer_norm(ggml_context *, ggml_tensor *input, ggml_tensor *weight, ggml_tensor *bias);
void initialize();
struct GraphInput {
    ggml_tensor *tensor;
    std::span<const float> values;
};
std::vector<float> run_graph(ggml_context *context, ggml_tensor *output,
                             std::initializer_list<GraphInput> inputs, Stop stop);
} // namespace voc::ggml
