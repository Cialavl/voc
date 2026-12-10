#pragma once

#include <torch/torch.h>

#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace rvc::core {

/// CUDA Graph 缓存：对固定形状/设备/类型的调用序列捕获一次，之后按 key 重放。
///
/// 用法（仅 CUDA）：
///   CudaGraphCache cache;
///   auto output = cache.run("netg", inputs, [&](const std::vector<torch::Tensor>& static_inputs) {
///       return synthesizer->infer(static_inputs[0], ...);
///   });
///
/// 约定：
///   - inputs 的 shape/dtype/device 必须稳定（同一 key 首次调用时确定）；
///   - 首次调用会先 warmup 再在独立 stream 上捕获（一次性开销），之后只 replay；
///   - 返回值的 clone（独立内存），调用方可以安全持有；
///   - 捕获期间不要做 host 同步（.item()/cudaMemcpy 等）；
///   - 内部有随机算子（randn）时捕获会把随机数固化；需要随机性的路径请把噪声作为 input 传入。
///
/// 非 CUDA 构建下调用会抛 std::runtime_error。
class CudaGraphCache {
 public:
    using Function = std::function<torch::Tensor(const std::vector<torch::Tensor>&)>;

    /// 最多保留 max_entries 个捕获，优先淘汰最久未使用的项。
    explicit CudaGraphCache(std::size_t max_entries = 9);
    ~CudaGraphCache();
    CudaGraphCache(CudaGraphCache&&) noexcept;
    CudaGraphCache& operator=(CudaGraphCache&&) noexcept;
    CudaGraphCache(const CudaGraphCache&) = delete;
    CudaGraphCache& operator=(const CudaGraphCache&) = delete;

    torch::Tensor run(const std::string& key,
                      const std::vector<torch::Tensor>& inputs,
                      const Function& function);

    void clear();
    bool contains(const std::string& key) const;

 private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace rvc::core
