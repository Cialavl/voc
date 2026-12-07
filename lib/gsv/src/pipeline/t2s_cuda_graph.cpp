#include "pipeline/t2s_cuda_graph.hpp"

#include "core/log.hpp"
#include "pipeline/t2s_attention.hpp"
#include "pipeline/t2s_flash_cache.hpp"

#ifdef GSV_WITH_CUDA
#include <ATen/cuda/CUDAGraph.h>
#include <ATen/ops/arange.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include <ATen/ops/layer_norm.h>
#include <ATen/ops/linear.h>
#include <ATen/ops/ones.h>
#include <ATen/ops/zeros.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#endif

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string_view>

namespace gsv::pipeline {

struct T2SCudaGraph::Impl {
    std::int64_t length = 0;
    std::int64_t capacity = 0;
    std::vector<at::Tensor> keys;
    std::vector<at::Tensor> values;
#ifdef GSV_WITH_CUDA
    struct Layer {
        at::Tensor qkv, qkv_bias, output, output_bias;
        at::Tensor norm1, norm1_bias, norm2, norm2_bias;
        at::Tensor mlp1, mlp1_bias, mlp2, mlp2_bias;
        double eps1, eps2;
    };
    std::vector<Layer> layers;
    std::int64_t heads = 0;
    bool flash = false;
    bool use_graph = true;
    at::Tensor padding;
    c10::List<at::Tensor> prefix_k, prefix_v;
    at::Tensor input, index, allowed, offsets, output;
    at::cuda::CUDAGraph graph;

    at::Tensor to_heads(const at::Tensor& tensor) const {
        return tensor.reshape({tensor.size(0), tensor.size(1), heads, -1}).transpose(1, 2);
    }

    void bind(const c10::List<at::Tensor>& prefix_keys, const c10::List<at::Tensor>& prefix_values,
              const at::Tensor& blocked_prefix) {
        length = prefix_keys.get(0).size(1);
        index.fill_(length);
        if (flash) {
            prefix_k = prefix_keys.copy();
            prefix_v = prefix_values.copy();
            const auto batch = input.size(0);
            auto order = offsets.narrow(0, 0, length).expand({batch, length});
            if (blocked_prefix.defined()) {
                const auto blocked = blocked_prefix.select(1, 0).select(1, 0);
                padding.copy_(blocked.sum(1));
                // Keep the source order of valid positions, including the prompt
                // following left-padded text. The fused kernel takes per-row lengths.
                order = (order + blocked.to(at::kLong) * length).argsort(std::int64_t{1}, false);
            } else padding.zero_();
            auto gather = order.unsqueeze(-1).expand({batch, length, input.size(-1)});
            for (std::size_t i = 0; i < keys.size(); ++i) {
                keys[i].narrow(2, 0, length).copy_(to_heads(prefix_keys.get(i).gather(1, gather)));
                values[i].narrow(2, 0, length).copy_(to_heads(prefix_values.get(i).gather(1, gather)));
            }
            return;
        }
        allowed.fill_(true);
        if (blocked_prefix.defined()) {
            allowed.narrow(3, 0, length).copy_(blocked_prefix.narrow(1, 0, 1).logical_not());
        }
        for (std::size_t i = 0; i < keys.size(); ++i) {
            keys[i].narrow(2, 0, length).copy_(to_heads(prefix_keys.get(i)));
            values[i].narrow(2, 0, length).copy_(to_heads(prefix_values.get(i)));
            // Masked entries must remain finite even when a kernel reads them.
            keys[i].slice(2, length).zero_();
            values[i].slice(2, length).zero_();
        }
    }

    at::Tensor decode() {
        auto x = input;
        const auto batch = x.size(0);
        const auto hidden = x.size(2);
        const auto mask = flash ? at::Tensor() : allowed.logical_and(offsets.le(index));
        const auto lengths = flash ? (index - padding).to(at::kInt) : at::Tensor();
        const auto project = [this](const at::Tensor& x, const at::Tensor& w, const at::Tensor& b) {
            return flash ? flash_projection(x,w,b) : at::linear(x,w,b);
        };
        for (std::size_t i = 0; i < layers.size(); ++i) {
            const auto& layer = layers[i];
            auto qkv = project(x, layer.qkv, layer.qkv_bias).chunk(3, -1);
            at::Tensor attn;
            if (flash) {
                const auto shape = std::array<std::int64_t,4>{batch, 1, heads, hidden / heads};
                attn = flash_cache_step(qkv[0].reshape(shape), keys[i].transpose(1,2), values[i].transpose(1,2),
                                        qkv[1].reshape(shape), qkv[2].reshape(shape), lengths);
            } else {
                keys[i].index_copy_(2, index, to_heads(qkv[1]));
                values[i].index_copy_(2, index, to_heads(qkv[2]));
                attn = t2s_attention(to_heads(qkv[0]), keys[i], values[i], mask).transpose(1, 2);
            }
            x = x + project(attn.reshape({batch, 1, hidden}), layer.output, layer.output_bias);
            x = at::layer_norm(x, {hidden}, layer.norm1, layer.norm1_bias, layer.eps1);
            x = x + project(project(x, layer.mlp1, layer.mlp1_bias).relu(), layer.mlp2, layer.mlp2_bias);
            x = at::layer_norm(x, {hidden}, layer.norm2, layer.norm2_bias, layer.eps2);
        }
        return x;
    }
#endif
};

T2SCudaGraph::T2SCudaGraph(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
T2SCudaGraph::~T2SCudaGraph() = default;

bool T2SCudaGraph::available(bool enabled, const c10::Device& device) {
#ifdef GSV_WITH_CUDA
    const auto* env = std::getenv("CUDAGraph");
    if (!enabled || !device.is_cuda() || (env && std::string_view(env)=="0")) return false;
    const auto count=c10::cuda::device_count();
    return count>0 && (!device.has_index() || device.index()<count);
#else
    (void)enabled;
    (void)device;
    return false;
#endif
}

std::unique_ptr<T2SCudaGraph> T2SCudaGraph::capture(
    const torch::jit::Module& transformer, const at::Tensor& example,
    const c10::List<at::Tensor>& keys, const c10::List<at::Tensor>& values,
    const at::Tensor& blocked_prefix, std::int64_t capacity, bool flash, bool use_graph) {
#ifdef GSV_WITH_CUDA
    try {
        c10::cuda::CUDAGuard device_guard(example.device());
        auto impl = std::make_unique<Impl>();
        impl->flash = flash;
        impl->use_graph = use_graph;
        impl->capacity = capacity;
        impl->input = at::zeros({example.size(0), 1, example.size(-1)}, example.options());
        impl->index = at::zeros({1}, example.options().dtype(at::kLong));
        impl->offsets = at::arange(impl->capacity, impl->index.options());
        for (const auto& block : transformer.attr("blocks").toModule().children()) {
            const auto mlp = block.attr("mlp").toModule();
            impl->heads = block.attr("num_heads").toInt();
            impl->layers.push_back({block.attr("qkv_w").toTensor(), block.attr("qkv_b").toTensor(),
                block.attr("out_w").toTensor(), block.attr("out_b").toTensor(),
                block.attr("norm_w1").toTensor(), block.attr("norm_b1").toTensor(),
                block.attr("norm_w2").toTensor(), block.attr("norm_b2").toTensor(),
                mlp.attr("w1").toTensor(), mlp.attr("b1").toTensor(), mlp.attr("w2").toTensor(),
                mlp.attr("b2").toTensor(), block.attr("norm_eps1").toDouble(), block.attr("norm_eps2").toDouble()});
        }
        if (impl->layers.size() != keys.size() || impl->heads <= 0 || example.size(-1) % impl->heads) return {};
        if (flash) {
            const auto dim = example.size(-1) / impl->heads;
            if (dim > 256 || dim % 8) return {};
            impl->padding = at::zeros({example.size(0)}, impl->index.options());
        } else impl->allowed = at::ones({example.size(0), impl->heads, 1, impl->capacity}, example.options().dtype(at::kBool));
        for (std::size_t i = 0; i < keys.size(); ++i) {
            const auto head_dim = example.size(-1) / impl->heads;
            auto key = flash
                ? at::empty({example.size(0), impl->capacity, impl->heads, head_dim}, example.options()).transpose(1,2)
                : at::empty({example.size(0), impl->heads, impl->capacity, head_dim}, example.options());
            auto value = at::empty_like(key);
            impl->keys.push_back(std::move(key));
            impl->values.push_back(std::move(value));
        }
        impl->bind(keys, values, blocked_prefix);
        c10::cuda::getCurrentCUDAStream(example.get_device()).synchronize();
        const auto side = c10::cuda::getStreamFromPool(false, example.get_device());
        c10::cuda::CUDAStreamGuard stream_guard(side);
        (void)impl->decode();
        side.synchronize();
        if (!use_graph) {
            gsv::log::info("T2S FlashAttention KV cache ready: batch={} capacity={}", example.size(0), impl->capacity);
            return std::unique_ptr<T2SCudaGraph>(new T2SCudaGraph(std::move(impl)));
        }
        impl->graph.capture_begin({}, cudaStreamCaptureModeThreadLocal);
        try {
            impl->output = impl->decode();
        } catch (...) {
            try { impl->graph.capture_end(); } catch (...) {}
            throw;
        }
        impl->graph.capture_end();
        gsv::log::info("T2S CUDA Graph captured: batch={} capacity={}", example.size(0), impl->capacity);
        if (flash) gsv::log::info("T2S FlashAttention KV cache captured");
        return std::unique_ptr<T2SCudaGraph>(new T2SCudaGraph(std::move(impl)));
    } catch (const std::exception& error) {
        gsv::log::warn("T2S CUDA Graph unavailable, using eager decode: {}", error.what());
    }
#else
    (void)transformer; (void)example; (void)keys;
    (void)values; (void)blocked_prefix; (void)capacity; (void)flash; (void)use_graph;
#endif
    return {};
}

T2SCudaGraph* T2SCudaGraphCache::acquire(const torch::jit::Module& transformer, const at::Tensor& example,
    const c10::List<at::Tensor>& keys, const c10::List<at::Tensor>& values,
    const at::Tensor& blocked_prefix, std::int64_t decode_steps, bool use_flash_attention, bool use_cuda_graph) {
#ifdef GSV_WITH_CUDA
    const bool graph_enabled = T2SCudaGraph::available(use_cuda_graph, example.device());
    const bool flash = use_flash_attention && flash_cache_available(example);
    if (keys.empty() || decode_steps <= 0 || (!graph_enabled && !flash)) return nullptr;
    constexpr std::int64_t budget = 128 * 1024 * 1024;
    constexpr std::int64_t bucket = 64;
    const auto prefix = keys.get(0).size(1);
    const auto width = example.size(0) * example.size(-1) *
                       static_cast<std::int64_t>(2 * example.element_size() * keys.size());
    const auto capacity = std::min(budget / width, ((prefix + decode_steps + bucket - 1) / bucket) * bucket);
    if (capacity - prefix < std::min<std::int64_t>(decode_steps, 16)) return nullptr;
    const Signature signature{transformer._ivalue(), example.device(),
        c10::cuda::getCurrentCUDAStream(example.get_device()).id(), example.scalar_type(),
        example.size(0), example.size(-1), capacity, use_flash_attention, graph_enabled};
    if (last_failed_ && *last_failed_==signature) return nullptr;
    const auto found = std::find_if(entries_.begin(), entries_.end(), [&](const Entry& entry) {
        return entry.signature == signature;
    });
    if (found != entries_.end()) {
        found->graph->impl_->bind(keys, values, blocked_prefix);
        entries_.splice(entries_.begin(), entries_, found);
        gsv::log::info("T2S {} reused: batch={} capacity={}", graph_enabled ? "CUDA Graph" : "FlashAttention KV cache",
                       signature.batch, capacity);
        return entries_.front().graph.get();
    }
    auto graph = T2SCudaGraph::capture(transformer, example, keys, values, blocked_prefix, capacity, flash, graph_enabled);
    if (!graph && flash && graph_enabled)
        graph = T2SCudaGraph::capture(transformer, example, keys, values, blocked_prefix, capacity, false, true);
    if (!graph) {
        last_failed_=signature;
        return nullptr;
    }
    if (entries_.size()==2) entries_.pop_back();
    entries_.push_front({signature, std::move(graph)});
    return entries_.front().graph.get();
#else
    (void)transformer; (void)example; (void)keys; (void)values;
    (void)blocked_prefix; (void)decode_steps; (void)use_flash_attention; (void)use_cuda_graph;
    return nullptr;
#endif
}

bool T2SCudaGraph::full() const { return impl_->length == impl_->capacity; }

at::Tensor T2SCudaGraph::predict(torch::jit::Module& predictor, const at::Tensor& hidden) const {
#ifdef GSV_WITH_CUDA
    if (impl_->flash && predictor.hasattr("weight")) {
        const auto bias = predictor.hasattr("bias") ? predictor.attr("bias") : c10::IValue{};
        return flash_projection(hidden, predictor.attr("weight").toTensor(), bias.isTensor() ? bias.toTensor() : at::Tensor{});
    }
#endif
    return predictor.forward({hidden}).toTensor();
}

at::Tensor T2SCudaGraph::step(const at::Tensor& position) {
#ifdef GSV_WITH_CUDA
    if (impl_->length == impl_->capacity) throw std::logic_error("T2S CUDA Graph KV cache is full");
    impl_->input.copy_(position);
    impl_->index.fill_(impl_->length++);
    if (!impl_->use_graph) return impl_->decode();
    impl_->graph.replay();
    return impl_->output;
#else
    (void)position;
    throw std::logic_error("T2S CUDA Graph requires a CUDA build");
#endif
}

void T2SCudaGraph::export_cache(c10::List<at::Tensor>& keys, c10::List<at::Tensor>& values) const {
#ifdef GSV_WITH_CUDA
    if (impl_->flash) {
        const auto prefix = impl_->prefix_k.get(0).size(1);
        const auto count = impl_->length - prefix;
        const auto batch = impl_->input.size(0), hidden = impl_->input.size(-1);
        const auto positions = (impl_->offsets.narrow(0, prefix, count) - impl_->padding.unsqueeze(1))
            .reshape({batch,1,count,1}).expand({batch,impl_->heads,count,hidden / impl_->heads});
        for (std::size_t i = 0; i < impl_->keys.size(); ++i) {
            const auto unpack = [&](const at::Tensor& cache) {
                return cache.gather(2, positions).transpose(1, 2).reshape({batch, count, hidden});
            };
            keys.set(i, at::cat({impl_->prefix_k.get(i), unpack(impl_->keys[i])}, 1));
            values.set(i, at::cat({impl_->prefix_v.get(i), unpack(impl_->values[i])}, 1));
        }
        return;
    }
#endif
    for (std::size_t i = 0; i < impl_->keys.size(); ++i) {
        const auto batch = impl_->keys[i].size(0);
        keys.set(i, impl_->keys[i].narrow(2, 0, impl_->length).transpose(1, 2).reshape({batch, impl_->length, -1}));
        values.set(i, impl_->values[i].narrow(2, 0, impl_->length).transpose(1, 2).reshape({batch, impl_->length, -1}));
    }
}

}
