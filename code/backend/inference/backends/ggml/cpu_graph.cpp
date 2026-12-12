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

Backend cuda_backend() {
    initialize();
    Backend gpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr), ggml_backend_free);
    if (!gpu) throw std::runtime_error("无法初始化 FunASR CUDA 后端");
    return gpu;
}

Weights::Weights(const std::filesystem::path &file, Execution run) {
    initialize();
    std::FILE *stream = nullptr;
    if (_wfopen_s(&stream, file.c_str(), L"rb") != 0)
        throw std::runtime_error("无法打开 GGUF 权重");
    const std::unique_ptr<std::FILE, decltype(&std::fclose)> input(stream, std::fclose);
    ggml_context *context = nullptr;
    metadata.reset(gguf_init_from_file_ptr(stream, {run.gpu != nullptr, &context}));
    tensors.reset(context);
    if (!metadata || !tensors)
        throw std::runtime_error("读取 GGUF 权重失败");
    if (!run.gpu) return;

    // Read straight into a device-backed GGUF context. Keep only a bounded upload buffer on the host.
    run.check();
    buffer.reset(ggml_backend_alloc_ctx_tensors(context, run.gpu));
    if (!buffer) throw std::runtime_error("CUDA 显存不足，无法分配 GGUF 权重");
    ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::vector<std::byte> staging(4 * 1024 * 1024);
    auto *gg = metadata.get();
    for (int64_t i = 0; i < gguf_get_n_tensors(gg); ++i) {
        auto *tensor = g(gguf_get_tensor_name(gg, i));
        const auto offset = gguf_get_data_offset(gg) + gguf_get_tensor_offset(gg, i);
        if (_fseeki64(stream, static_cast<__int64>(offset), SEEK_SET) != 0)
            throw std::runtime_error("GGUF 权重偏移无效");
        for (std::size_t pos = 0; pos < ggml_nbytes(tensor);) {
            run.check();
            const auto n = std::min(staging.size(), ggml_nbytes(tensor) - pos);
            if (std::fread(staging.data(), 1, n, stream) != n)
                throw std::runtime_error("GGUF 权重被截断");
            ggml_backend_tensor_set(tensor, staging.data(), pos, n);
            pos += n;
        }
    }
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
    if (!buffer) return static_cast<const float *>(value->data);
    // CMVN and Paraformer CIF run on the host. Never dereference a CUDA pointer here.
    auto [it, inserted] = host_values.try_emplace(key, count);
    if (inserted) ggml_backend_tensor_get(value, it->second.data(), 0, ggml_nbytes(value));
    return it->second.data();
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
                             Execution stop) {
    stop.check();
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> cpu(ggml_backend_cpu_init(),
                                                                    ggml_backend_free);
    if (!cpu)
        throw std::runtime_error("无法初始化 GGML CPU 后端");
    auto *graph = ggml_new_graph_custom(ctx, 32768, false);
    ggml_build_forward_expand(graph, output);
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> alloc(nullptr, ggml_gallocr_free);
    std::unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)> scheduler(nullptr, ggml_backend_sched_free);
    if (stop.gpu) {
        ggml_backend_t backends[]{stop.gpu, cpu.get()};
        scheduler.reset(ggml_backend_sched_new(backends, nullptr, 2, 32768, false, true));
        if (!scheduler || !ggml_backend_sched_alloc_graph(scheduler.get(), graph))
            throw std::runtime_error("无法分配 FunASR CUDA 计算图");
        // Do not advertise CUDA if the entire model would run on the CPU.
        bool accelerated = false;
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            auto *node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_MUL_MAT && ggml_backend_sched_get_tensor_backend(scheduler.get(), node) == stop.gpu) {
                accelerated = true;
                break;
            }
        }
        if (!accelerated) throw std::runtime_error("FunASR 计算图没有可用的 CUDA 矩阵运算");
    } else {
        alloc.reset(ggml_gallocr_new(ggml_backend_cpu_buffer_type()));
        if (!alloc || !ggml_gallocr_alloc_graph(alloc.get(), graph)) throw std::bad_alloc();
    }
    if (output->type != GGML_TYPE_F32 || !ggml_is_contiguous(output))
        throw std::invalid_argument("GGML 图输出需要连续的 F32 张量");
    for (const auto &[tensor, values] : inputs) {
        if (!tensor || tensor->type != GGML_TYPE_F32 || !ggml_is_contiguous(tensor) ||
            values.size_bytes() != ggml_nbytes(tensor))
            throw std::invalid_argument("GGML 输入数据与张量不匹配");
        ggml_backend_tensor_set(tensor, values.data(), 0, values.size_bytes());
    }
    ggml_backend_cpu_set_n_threads(cpu.get(), 8);
    ggml_backend_cpu_set_abort_callback(cpu.get(), Stop::poll, static_cast<Stop *>(&stop));
    stop.check();
    const auto status = scheduler ? ggml_backend_sched_graph_compute(scheduler.get(), graph)
                                  : ggml_backend_graph_compute(cpu.get(), graph);
    stop.check();
    if (status != GGML_STATUS_SUCCESS)
        throw std::runtime_error("GGML 计算图执行失败");
    std::vector<float> result(ggml_nelements(output));
    ggml_backend_tensor_get(output, result.data(), 0, ggml_nbytes(output));
    return result;
}
} // namespace voc::ggml
