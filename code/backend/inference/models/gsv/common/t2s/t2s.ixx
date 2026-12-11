module;
#include <c10/core/Stream.h>
#include <torch/types.h>

export module gsv.t2s;
import std;
import gsv.t2s.checkpoint;
import gsv.t2s.plan;

export extern "C++" {

namespace torch::jit { struct Module; }

// ============================================================================
// 批量自回归解码
//
// 使用 <models>/t2s_batch.pt 的预填充和单步解码，由 C++ 缩减活动批次。
// 支持单步解码的图按源项目 eager 规则裁剪结果。只有 forward 的旧图沿用完整前向。
//
//   inputs : all_phones[B,Lmax] int64（左侧 pad 0） / all_phones_len[B] int64
//            all_bert[B,1024,Lmax] fp32（左侧 pad 0） / prompt_semantic[B,Tp] int64
//            top_k:int / top_p:double / temperature:double / repetition_penalty:double
//   outputs: tokens[B,Tmax] int64（左侧 pad 0，每行末尾 counts[i] 个是有效语义 token）
//            counts[B] int64
//
// 约定：RNG 由调用方在整次 run 开始处 seed 一次（与串行 t2s.pt 路径的
// "set_seed + pipeline_options.reseed=false" 约定一致）；本类不做 seed。
// 设备：CPU fp32（默认）或 CUDA（fp32 / fp16）——task-34 阶段 2（已实现，见 BatchT2SOptions）：
//   * 导出图权重全部是 register_buffer + 常量从输入派生（device/dtype 动态），可 .to(cuda)/.half()；
//   * CUDA 时优先加载 <models>/t2s_batch_gpu_half.pt（与 t2s_batch.pt 同一图，缺失则回退 t2s_batch.pt）；
//   * GPU 加载/迁移失败时自动回退 CPU fp32 并 warn（不影响可用性）。
// ============================================================================

namespace gsv::pipeline {

struct BatchT2SItem {
    torch::Tensor phones1;  // [1,Ti] int64  目标文本音素
    torch::Tensor bert1;    // [Ti,1024] fp32 目标文本音素级 BERT
};

struct BatchT2SRequest {
    torch::Tensor prompt_semantic;  // [1,Tp] int64（参考音语义 token；内部 expand 到 B 行）
    torch::Tensor phones0;          // [1,T0] int64（参考文本音素）
    torch::Tensor bert0;            // [T0,1024] fp32（参考文本 BERT）
    std::vector<BatchT2SItem> items;
    std::int64_t top_k = 15;
    double top_p = 1.0;
    double temperature = 1.0;
    double repetition_penalty = 1.35;
    bool use_flash_attention = true;
    bool use_cuda_graph = false;
};

struct BatchT2SResult {
    std::vector<torch::Tensor> pred_semantic;  // 每项 [1,1,T] int64（与串行 t2s.pt 同口径）
    std::vector<std::int64_t> token_counts;    // 每项有效 token 数
    double seconds = 0.0;
    std::int64_t max_len = 0;
    std::int64_t decode_rows = 0;          // 含预填充的实际行数
    std::int64_t unpruned_decode_rows = 0; // 相同步数下固定批宽会计算的行数
};

// GPU/CPU 选择（task-34）。默认 = 阶段 1 行为（CPU fp32）。
struct BatchT2SOptions {
    std::filesystem::path models_dir;
    std::shared_ptr<const gsv::model::GptCheckpoint> gpt_checkpoint;
    bool use_cuda = false;       // true = 图搬 CUDA（需 CUDA 构建；失败回退 CPU）
    bool half = false;           // 仅在 use_cuda 时有效：权重转 half（fp16）
    int device_index = 0;
    bool prefer_gpu_graph = true;  // CUDA 时优先 t2s_batch_gpu_half.pt（缺失回退 t2s_batch.pt）
};

class BatchT2S {
public:
    explicit BatchT2S(BatchT2SOptions options);
    explicit BatchT2S(std::filesystem::path models_dir) : BatchT2S(BatchT2SOptions{std::move(models_dir)}) {}
    ~BatchT2S();
    BatchT2S(BatchT2S&&) noexcept;
    BatchT2S& operator=(BatchT2S&&) noexcept;
    BatchT2S(const BatchT2S&) = delete;
    BatchT2S& operator=(const BatchT2S&) = delete;

    // t2s_batch.pt（或 GPU 变体）是否存在（不加载）
    [[nodiscard]] bool available() const;
    [[nodiscard]] std::filesystem::path module_path() const;
    // 实际生效的设备/精度（加载后有效；加载前按 options 预估）：用于日志/诊断
    [[nodiscard]] bool using_gpu() const;
    [[nodiscard]] bool using_half() const;
    [[nodiscard]] std::string device_note() const;
    // 加载图（第一次 run 也会自动加载）
    void warm_up();
    [[nodiscard]] bool loaded() const;
    [[nodiscard]] double resident_megabytes() const;

    // 跑一个 batch（items.size() >= 1）。异常用 std::runtime_error 抛出。
    BatchT2SResult run(const BatchT2SRequest& request);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace gsv::pipeline

namespace gsv::pipeline {

class T2SCudaGraph {
public:
    static bool available(bool enabled, const c10::Device& device);
    ~T2SCudaGraph();

    bool full() const;
    at::Tensor step(const at::Tensor& position);
    void export_cache(c10::List<at::Tensor>& keys, c10::List<at::Tensor>& values) const;

private:
    friend class T2SCudaGraphCache;
    static std::unique_ptr<T2SCudaGraph> capture(
        const torch::jit::Module& transformer, const at::Tensor& example,
        const c10::List<at::Tensor>& keys, const c10::List<at::Tensor>& values,
        const at::Tensor& blocked_prefix, std::int64_t capacity, bool flash, bool use_graph);
    struct Impl;
    explicit T2SCudaGraph(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

// Owned by a serialized T2S session. A lease is valid until the next acquisition.
class T2SCudaGraphCache {
public:
    T2SCudaGraph* acquire(const torch::jit::Module& transformer, const at::Tensor& example,
        const c10::List<at::Tensor>& keys, const c10::List<at::Tensor>& values,
        const at::Tensor& blocked_prefix, std::int64_t decode_steps, bool use_flash_attention,
        bool use_cuda_graph = true);

private:
    struct Signature {
        c10::intrusive_ptr<c10::ivalue::Object> transformer;
        c10::Device device;
        c10::StreamId stream;
        at::ScalarType dtype;
        std::int64_t batch;
        std::int64_t hidden;
        std::int64_t capacity;
        bool use_flash_attention;
        bool use_graph;
        bool operator==(const Signature&) const = default;
    };
    struct Entry {
        Signature signature;
        std::unique_ptr<T2SCudaGraph> graph;
    };
    std::list<Entry> entries_;
    std::optional<Signature> last_failed_;
};

}

namespace gsv::pipeline {
BatchT2SResult decode_pruned(torch::jit::Module& module, const BatchT2SRequest& request,
    T2SCudaGraphCache& cache, const torch::Tensor& phones, const std::vector<std::int64_t>& lengths,
    const torch::Tensor& bert, const torch::Tensor& prompt);
}

namespace gsv::pipeline {

struct SemanticInputs {
    const torch::Tensor& phones0;
    const torch::Tensor& phones1;
    const torch::Tensor& bert0;
    const torch::Tensor& bert1;
    const torch::Tensor& top_k;
    double top_p;
    double temperature;
    double repetition_penalty;
    bool use_flash_attention;
    bool use_cuda_graph;
};

}

namespace gsv::pipeline {

// Reuse the loaded graph's weights, prefill, KV step and sampler. C++ owns the
// decode loop so the acoustic stage can consume a stable prefix before EOS.
void decode_semantic_prefixes(torch::jit::Module& t2s, const torch::Tensor& prompt,
                             T2SCudaGraphCache& graph_cache,
                             const SemanticInputs& inputs, const torch::Device& device,
                             std::int64_t interval, std::stop_token stop,
                             const std::function<void(const torch::Tensor&, bool)>& consume);

// Returns an undefined tensor for archives that only expose a complete forward.
torch::Tensor decode_semantic_eager(torch::jit::Module& t2s, const torch::Tensor& prompt,
                                   T2SCudaGraphCache& graph_cache,
                                   const SemanticInputs& inputs, const torch::Device& device);

}

namespace gsv::pipeline {

// Install the request-controlled SDPA operator before a CUDA T2S module is run.
void configure_t2s_attention(torch::jit::Module& module);
at::Tensor t2s_attention(const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
                         const std::optional<at::Tensor>& mask, double dropout = 0.0, bool causal = false,
                         std::optional<double> scale = {}, bool grouped_query = false);

class T2SAttentionScope {
public:
    explicit T2SAttentionScope(bool use_flash_attention);
    ~T2SAttentionScope();
    T2SAttentionScope(const T2SAttentionScope&) = delete;
    T2SAttentionScope& operator=(const T2SAttentionScope&) = delete;

private:
    bool previous_;
};

}

namespace gsv::pipeline {
bool flash_cache_available(const at::Tensor& example);

// Layout of query, updates and caches is [batch, sequence, heads, head dimension].
// Each entry in lengths is the number of valid cached positions before this step.
at::Tensor flash_cache_step(at::Tensor query, const at::Tensor& keys, const at::Tensor& values,
                            const at::Tensor& new_key, const at::Tensor& new_value, const at::Tensor& lengths);
}

}
