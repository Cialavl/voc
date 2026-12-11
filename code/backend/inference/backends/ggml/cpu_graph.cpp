module;
#include <ggml-alloc.h>
#include <ggml-cpu.h>
#include <gguf.h>
#include <cstdio>

module voc.inference.backends.ggml.cpu_graph;
import std;

namespace voc::ggml {
void initialize() {
    static std::once_flag once;
    std::call_once(once, [] {
        ggml_time_init();
        ggml_backend_load_all();
    });
}

Weights::Weights(const std::filesystem::path &file) {
    initialize();
    std::FILE *stream = nullptr;
    if (_wfopen_s(&stream, file.c_str(), L"rb") != 0)
        throw std::runtime_error("无法打开 GGUF 权重");
    const std::unique_ptr<std::FILE, decltype(&std::fclose)> input(stream, std::fclose);
    ggml_context *context = nullptr;
    metadata.reset(gguf_init_from_file_ptr(stream, {false, &context}));
    tensors.reset(context);
    if (!metadata || !tensors)
        throw std::runtime_error("读取 GGUF 权重失败");
}
ggml_tensor *Weights::g(const std::string &key) const {
    auto *tensor = ggml_get_tensor(tensors.get(), key.c_str());
    if (!tensor)
        throw std::runtime_error("GGUF 缺少张量：" + key);
    return tensor;
}
const float *Weights::floats(const std::string &key, std::size_t count) const {
    const auto *value = g(key);
    if (value->type != GGML_TYPE_F32 || !value->data || ggml_nelements(value) != count)
        throw std::runtime_error("GGUF 张量维度或精度无效：" + key);
    return static_cast<const float *>(value->data);
}
bool Weights::has(const std::string &key) const {
    return ggml_get_tensor(tensors.get(), key.c_str()) != nullptr;
}
int Weights::integer(const char *key, int fallback) const {
    const auto id = gguf_find_key(metadata.get(), key);
    if (id < 0)
        return fallback;
    if (gguf_get_kv_type(metadata.get(), id) != GGUF_TYPE_UINT32)
        throw std::runtime_error(key);
    return static_cast<int>(gguf_get_val_u32(metadata.get(), id));
}
float Weights::real(const char *key, float fallback) const {
    const auto id = gguf_find_key(metadata.get(), key);
    if (id < 0)
        return fallback;
    if (gguf_get_kv_type(metadata.get(), id) != GGUF_TYPE_FLOAT32)
        throw std::runtime_error(key);
    return gguf_get_val_f32(metadata.get(), id);
}
ggml_tensor *linear(ggml_context *c, ggml_tensor *w, ggml_tensor *b, ggml_tensor *x) {
    auto y = ggml_mul_mat(c, w, x);
    return b ? ggml_add(c, y, b) : y;
}
ggml_tensor *layer_norm(ggml_context *c, ggml_tensor *x, ggml_tensor *g, ggml_tensor *b) {
    return ggml_add(c, ggml_mul(c, ggml_norm(c, x, 1e-5f), g), b);
}

Context graph_context() {
    initialize();
    constexpr std::size_t nodes = 32768;
    Context ctx(ggml_init({nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(nodes, false) + 4096,
                           nullptr, true}),
                ggml_free);
    if (!ctx)
        throw std::bad_alloc();
    return ctx;
}
std::vector<float> run_graph(ggml_context *ctx, ggml_tensor *output, std::initializer_list<GraphInput> inputs,
                             Stop stop) {
    stop.check();
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> cpu(ggml_backend_cpu_init(),
                                                                    ggml_backend_free);
    if (!cpu)
        throw std::runtime_error("无法初始化 GGML CPU 后端");
    auto *graph = ggml_new_graph_custom(ctx, 32768, false);
    ggml_build_forward_expand(graph, output);
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> alloc(
        ggml_gallocr_new(ggml_backend_cpu_buffer_type()), ggml_gallocr_free);
    if (!alloc || !ggml_gallocr_alloc_graph(alloc.get(), graph))
        throw std::bad_alloc();
    if (output->type != GGML_TYPE_F32 || !ggml_is_contiguous(output))
        throw std::invalid_argument("GGML 图输出需要连续的 F32 张量");
    for (const auto &[tensor, values] : inputs) {
        if (!tensor || tensor->type != GGML_TYPE_F32 || !ggml_is_contiguous(tensor) ||
            values.size_bytes() != ggml_nbytes(tensor))
            throw std::invalid_argument("GGML 输入数据与张量不匹配");
        ggml_backend_tensor_set(tensor, values.data(), 0, values.size_bytes());
    }
    ggml_backend_cpu_set_n_threads(cpu.get(), 8);
    ggml_backend_cpu_set_abort_callback(cpu.get(), Stop::poll, &stop);
    const auto status = ggml_backend_graph_compute(cpu.get(), graph);
    stop.check();
    if (status != GGML_STATUS_SUCCESS)
        throw std::runtime_error("GGML 计算图执行失败");
    std::vector<float> result(ggml_nelements(output));
    ggml_backend_tensor_get(output, result.data(), 0, ggml_nbytes(output));
    return result;
}
} // namespace voc::ggml
