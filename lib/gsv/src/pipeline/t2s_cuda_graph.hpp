#pragma once

#include <c10/core/Stream.h>
#include <torch/script.h>

#include <list>
#include <memory>
#include <optional>

namespace gsv::pipeline {

class T2SCudaGraph {
public:
    static bool available(bool enabled, const c10::Device& device);
    ~T2SCudaGraph();

    bool full() const;
    at::Tensor predict(torch::jit::Module& predictor, const at::Tensor& hidden) const;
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
