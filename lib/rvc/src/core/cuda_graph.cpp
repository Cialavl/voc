#include "rvc/core/cuda_graph.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>

#if defined(RVC_WITH_CUDA)
#include <ATen/cuda/CUDAGraph.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAStream.h>
#endif

namespace rvc::core {

#if defined(RVC_WITH_CUDA)

namespace {

struct GraphEntry {
    at::cuda::CUDAGraph graph;
    std::vector<torch::Tensor> static_inputs;
    torch::Tensor static_output;
    std::uint64_t last_use = 0;
    bool captured = false;
};

bool same_signature(const std::vector<torch::Tensor>& a, const std::vector<torch::Tensor>& b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].sizes() != b[i].sizes() || a[i].scalar_type() != b[i].scalar_type() ||
            a[i].device() != b[i].device()) {
            return false;
        }
    }
    return true;
}

}  // namespace

struct CudaGraphCache::Impl {
    explicit Impl(std::size_t capacity) : max_entries(std::max<std::size_t>(1, capacity)) {}

    std::unordered_map<std::string, std::unique_ptr<GraphEntry>> entries;
    std::size_t max_entries;
    std::uint64_t use_count = 0;
};

CudaGraphCache::CudaGraphCache(std::size_t max_entries) : impl_(std::make_unique<Impl>(max_entries)) {}
CudaGraphCache::~CudaGraphCache() = default;
CudaGraphCache::CudaGraphCache(CudaGraphCache&&) noexcept = default;
CudaGraphCache& CudaGraphCache::operator=(CudaGraphCache&&) noexcept = default;

torch::Tensor CudaGraphCache::run(const std::string& key,
                                  const std::vector<torch::Tensor>& inputs,
                                  const Function& function) {
    for (const auto& input : inputs) {
        if (!input.is_cuda()) {
            throw std::runtime_error("CudaGraphCache: all inputs must be CUDA tensors");
        }
    }
    auto it = impl_->entries.find(key);
    if (it == impl_->entries.end()) {
        if (impl_->entries.size() == impl_->max_entries) {
            const auto oldest = std::ranges::min_element(impl_->entries, {}, [](const auto& item) {
                return item.second->last_use;
            });
            impl_->entries.erase(oldest);
        }
        it = impl_->entries.emplace(key, std::make_unique<GraphEntry>()).first;
    }
    auto& entry = *it->second;
    entry.last_use = ++impl_->use_count;

    if (entry.captured) {
        if (!same_signature(entry.static_inputs, inputs)) {
            throw std::runtime_error("CudaGraphCache: input signature changed for key " + key);
        }
        for (size_t i = 0; i < inputs.size(); ++i) {
            entry.static_inputs[i].copy_(inputs[i], /*non_blocking=*/true);
        }
        entry.graph.replay();
        return entry.static_output.clone();
    }

    // 首次：warmup（在独立 stream 上，避免污染调用方 stream 的 capture 状态）
    const auto device_index = inputs.front().get_device();
    auto side_stream = c10::cuda::getStreamFromPool(/*isHighPriority=*/false, device_index);
    c10::cuda::getCurrentCUDAStream(device_index).synchronize();
    {
        c10::cuda::CUDAStreamGuard guard(side_stream);
        for (int warmup = 0; warmup < 3; ++warmup) {
            (void)function(inputs);
        }
        c10::cuda::device_synchronize();
        entry.static_inputs.clear();
        entry.static_inputs.reserve(inputs.size());
        for (const auto& input : inputs) {
            entry.static_inputs.push_back(input.detach().clone().contiguous());
        }
        // 用静态输入再 warmup，让分配器为 capture 的私有 pool 做好缓存
        for (int warmup = 0; warmup < 2; ++warmup) {
            (void)function(entry.static_inputs);
        }
        c10::cuda::device_synchronize();

        entry.graph.capture_begin();
        try {
            entry.static_output = function(entry.static_inputs);
        } catch (...) {
            // Leave the side stream usable for subsequent eager inference.
            try { entry.graph.capture_end(); } catch (...) {}
            throw;
        }
        entry.graph.capture_end();
    }
    entry.captured = true;

    // capture 本身不执行，需要 replay 一次得到真实输出
    entry.graph.replay();
    c10::cuda::device_synchronize();
    return entry.static_output.clone();
}

void CudaGraphCache::clear() {
    impl_->entries.clear();
}

bool CudaGraphCache::contains(const std::string& key) const {
    const auto it = impl_->entries.find(key);
    return it != impl_->entries.end() && it->second->captured;
}

#else  // !RVC_WITH_CUDA

struct CudaGraphCache::Impl {};

CudaGraphCache::CudaGraphCache(std::size_t) : impl_(std::make_unique<Impl>()) {}
CudaGraphCache::~CudaGraphCache() = default;
CudaGraphCache::CudaGraphCache(CudaGraphCache&&) noexcept = default;
CudaGraphCache& CudaGraphCache::operator=(CudaGraphCache&&) noexcept = default;

torch::Tensor CudaGraphCache::run(const std::string&, const std::vector<torch::Tensor>&,
                                  const Function&) {
    throw std::runtime_error("CudaGraphCache requires a CUDA build (RVC_WITH_CUDA=ON)");
}

void CudaGraphCache::clear() {}
bool CudaGraphCache::contains(const std::string&) const { return false; }

#endif  // RVC_WITH_CUDA

}  // namespace rvc::core
