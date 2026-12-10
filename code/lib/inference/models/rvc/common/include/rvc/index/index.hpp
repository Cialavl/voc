#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>

namespace rvc::index {

/// faiss IndexIVFFlat（Flat code、METRIC_L2）只读读取器。
///
/// 直接解析 faiss 1.16 faiss.write_index 写出的二进制 .index 文件
/// （RVC 的 added_*.index 同格式），不依赖 faiss / Python。支持文件里的
/// quantizer（IndexFlatL2，fourcc "IxF2"）、DirectMap（无 / Array / Hashtable）
/// 与 ArrayInvertedLists（"ilar" 的 full / sprs 两种存法）。
///
/// 与 Python 侧 API 的对应关系：
///   dimension()/count()/nlist()/nprobe()  <->  index.d / index.ntotal /
///                                             index.nlist / index.nprobe
///   vectors()                             <->  index.reconstruct_n(0, ntotal)
///   search(queries, k)                    <->  index.search(queries, k)
///
/// 距离计算复刻 faiss 1.16 在 x86-64 上 SIMDLevel::NONE（基线 SSE2）的
/// fvec_L2sqr 运算次序，因此 scores 与用该 faiss 版本生成的参考数据
/// 逐 bit 一致（见 src/index/detail/l2_kernel.hpp 的说明）。
class FaissIndex {
 public:
    /// 读取 .index。文件不存在 / 不是受支持的 faiss 格式 / 内容损坏时
    /// 返回错误字符串（不抛异常）。
    static std::expected<std::unique_ptr<FaissIndex>, std::string> load(
        const std::filesystem::path& path);

    ~FaissIndex();
    FaissIndex(FaissIndex&&) noexcept;
    FaissIndex& operator=(FaissIndex&&) noexcept;
    FaissIndex(const FaissIndex&) = delete;
    FaissIndex& operator=(const FaissIndex&) = delete;

    int64_t dimension() const;
    int64_t count() const;
    int64_t nlist() const;
    int64_t nprobe() const;

    /// reconstruct_n(0, ntotal)：[count(), dimension()] float32。
    /// 倒排表里不存在的 id 对应行保持为 0（faiss 里这些行本来就没有定义）。
    torch::Tensor vectors() const;

    /// quantizer 的 centroid（index.quantizer.reconstruct_n(0, nlist)）：
    /// [nlist(), dimension()] CPU float32 连续张量。与 Python 侧
    /// index.quantizer.reconstruct_n(0, index.nlist) 一致。
    torch::Tensor centroids() const;

    /// 与 index.search(queries, k) 等价：queries [N, dimension()] float32，
    /// 返回 (scores [N, k] float32 平方 L2 距离, ids [N, k] int64)。
    /// 单个查询在 nprobe 个倒排表里找到的候选不足 k 个时，尾部填
    /// -1 / FLT_MAX（与 faiss 的 -1 标签、FLT_MAX 距离一致）。
    /// queries 会先复制成 CPU float32 连续张量；形状/dtype 不合法时抛
    /// std::invalid_argument。
    std::pair<torch::Tensor, torch::Tensor> search(const torch::Tensor& queries, int64_t k) const;

 private:
    struct Impl;
    explicit FaissIndex(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace rvc::index
