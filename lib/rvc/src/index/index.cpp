// rvc::index::FaissIndex 实现：校验/包装 detail::IvfFlatData。
//   - vectors(): faiss reconstruct_n(0, ntotal) 的等价实现（按 id 放回）
//   - search(): 与 faiss IndexIVFFlat::search 等价（nprobe 来自文件）
//
// 搜索距离与 faiss 参考数据逐 bit 一致：距离内核见 detail/l2_kernel.hpp。
// 候选/结果排序与 faiss 的 heap_push 语义一致：距离严格更小才替换，距离
// 相同时先扫描到的候选优先；输出按距离升序，候选不足 k 个时尾部填
// (-1, FLT_MAX)。

#include "rvc/index/index.hpp"

#include "detail/index_file.hpp"
#include "detail/l2_kernel.hpp"

#include <torch/torch.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <format>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace rvc::index {
namespace {

/// faiss 对“候选数不足 k”的位置填的分数（FLT_MAX）与标签（-1）。
constexpr float kMissingScore = std::numeric_limits<float>::max();
constexpr int64_t kMissingId = -1;

/// 结果堆里的一条候选：distance 越小越好；距离相同则先扫描到的更好
/// （对应 faiss heap_push 的严格比较：距离相等不替换已有结果）。
struct Candidate {
    float distance = 0.0F;
    int64_t id = kMissingId;
    int64_t sequence = 0;
};

bool better_candidate(const Candidate& lhs, const Candidate& rhs) {
    if (lhs.distance != rhs.distance) {
        return lhs.distance < rhs.distance;
    }
    return lhs.sequence < rhs.sequence;
}

/// 校验并规整查询张量：CPU、float32、2-D、[N, dimension]、连续。
torch::Tensor prepare_queries(const torch::Tensor& queries, int64_t dimension) {
    if (!queries.defined()) {
        throw std::invalid_argument("faiss index search queries tensor is undefined");
    }
    torch::Tensor prepared = queries.detach();
    if (!prepared.is_cpu()) {
        prepared = prepared.to(torch::kCPU);
    }
    if (prepared.scalar_type() != at::kFloat) {
        prepared = prepared.to(torch::kFloat32);
    }
    if (prepared.dim() != 2) {
        throw std::invalid_argument(
            std::format("faiss index search queries must be 2-D [N, {}] float32, got {} dims", dimension,
                        prepared.dim()));
    }
    if (prepared.size(1) != dimension) {
        throw std::invalid_argument(std::format(
            "faiss index search queries have dimension {}, expected {}", prepared.size(1), dimension));
    }
    return prepared.contiguous();
}

void ensure_alive(const void* impl, const char* method) {
    if (impl == nullptr) {
        throw std::runtime_error(std::format("FaissIndex::{} called on a moved-from index", method));
    }
}

}  // namespace

struct FaissIndex::Impl {
    explicit Impl(detail::IvfFlatData decoded) : data(std::move(decoded)) {}

    detail::IvfFlatData data;
};

FaissIndex::FaissIndex(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

FaissIndex::~FaissIndex() = default;

FaissIndex::FaissIndex(FaissIndex&&) noexcept = default;

FaissIndex& FaissIndex::operator=(FaissIndex&&) noexcept = default;

std::expected<std::unique_ptr<FaissIndex>, std::string> FaissIndex::load(
    const std::filesystem::path& path) {
    auto decoded = detail::read_ivf_flat(path);
    if (!decoded) {
        return std::unexpected(std::move(decoded.error()));
    }
    try {
        auto impl = std::make_unique<Impl>(std::move(*decoded));
        // 构造函数私有，不能用 std::make_unique。
        return std::unique_ptr<FaissIndex>{new FaissIndex(std::move(impl))};
    } catch (const std::exception& error) {
        return std::unexpected(
            std::format("failed to initialize faiss index {}: {}", path.string(), error.what()));
    }
}

int64_t FaissIndex::dimension() const {
    ensure_alive(impl_.get(), "dimension");
    return impl_->data.dimension;
}

int64_t FaissIndex::count() const {
    ensure_alive(impl_.get(), "count");
    return impl_->data.ntotal;
}

int64_t FaissIndex::nlist() const {
    ensure_alive(impl_.get(), "nlist");
    return impl_->data.nlist;
}

int64_t FaissIndex::nprobe() const {
    ensure_alive(impl_.get(), "nprobe");
    return impl_->data.nprobe;
}

torch::Tensor FaissIndex::vectors() const {
    ensure_alive(impl_.get(), "vectors");
    const auto& data = impl_->data;
    torch::NoGradGuard no_grad;
    auto result = torch::zeros(
        {data.ntotal, data.dimension},
        torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU));
    const int64_t dimension = data.dimension;
    float* const out = result.data_ptr<float>();
    const float* const codes = data.codes.data();
    const int64_t* const ids = data.ids.data();
    for (int64_t list = 0; list < data.nlist; ++list) {
        const int64_t begin = data.list_begin[static_cast<size_t>(list)];
        const int64_t end = data.list_begin[static_cast<size_t>(list) + 1];
        for (int64_t entry = begin; entry < end; ++entry) {
            const int64_t id = ids[entry];
            // faiss reconstruct_n 同样只填 [0, ntotal) 内的 id。
            if (id < 0 || id >= data.ntotal) {
                continue;
            }
            std::memcpy(out + id * dimension, codes + entry * dimension,
                        static_cast<size_t>(dimension) * sizeof(float));
        }
    }
    return result;
}

torch::Tensor FaissIndex::centroids() const {
    ensure_alive(impl_.get(), "centroids");
    const auto& data = impl_->data;
    torch::NoGradGuard no_grad;
    auto result = torch::empty(
        {data.nlist, data.dimension},
        torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU));
    std::memcpy(result.data_ptr<float>(), data.quantizer.data(),
                static_cast<size_t>(data.quantizer.size()) * sizeof(float));
    return result;
}

std::pair<torch::Tensor, torch::Tensor> FaissIndex::search(const torch::Tensor& queries,
                                                           int64_t k) const {
    ensure_alive(impl_.get(), "search");
    if (k <= 0) {
        throw std::invalid_argument(std::format("faiss index search k must be positive, got {}", k));
    }
    const auto& data = impl_->data;
    const torch::Tensor prepared = prepare_queries(queries, data.dimension);
    torch::NoGradGuard no_grad;

    const int64_t batch = prepared.size(0);
    const int64_t dimension = data.dimension;
    const int64_t nlist = data.nlist;
    // 文件里的 nprobe 可能大于 nlist（faiss 会跳过 -1 的倒排表，等价于 nprobe = nlist）。
    const int64_t effective_nprobe = std::min(std::max<int64_t>(data.nprobe, 1), nlist);

    auto scores = torch::empty(
        {batch, k}, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU));
    auto labels = torch::empty(
        {batch, k}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));
    if (batch == 0) {
        return {scores, labels};
    }

    const float* const query_data = prepared.data_ptr<float>();
    float* const score_data = scores.data_ptr<float>();
    int64_t* const label_data = labels.data_ptr<int64_t>();
    const float* const centroids = data.quantizer.data();
    const float* const codes = data.codes.data();
    const int64_t* const ids = data.ids.data();
    const int64_t* const list_begin = data.list_begin.data();

    std::vector<float> centroid_distances(static_cast<size_t>(nlist));
    std::vector<int32_t> list_order(static_cast<size_t>(nlist));
    std::vector<Candidate> heap;
    heap.reserve(static_cast<size_t>(std::min<int64_t>(k, 1024)));

    for (int64_t row = 0; row < batch; ++row) {
        const float* const query = query_data + row * dimension;

        // 1) 用与 faiss 相同的 L2 内核给 nlist 个 centroid 排序，取前 nprobe 个表。
        for (int64_t list = 0; list < nlist; ++list) {
            centroid_distances[static_cast<size_t>(list)] =
                detail::l2_squared(query, centroids + list * dimension, dimension);
        }
        std::iota(list_order.begin(), list_order.end(), int32_t{0});
        const auto list_less = [&centroid_distances](int32_t lhs, int32_t rhs) {
            const float lhs_distance = centroid_distances[static_cast<size_t>(lhs)];
            const float rhs_distance = centroid_distances[static_cast<size_t>(rhs)];
            if (lhs_distance != rhs_distance) {
                return lhs_distance < rhs_distance;
            }
            return lhs < rhs;
        };
        std::partial_sort(list_order.begin(),
                          list_order.begin() + static_cast<ptrdiff_t>(effective_nprobe),
                          list_order.end(), list_less);

        // 2) 扫描这些表，维护 k 个最优候选。
        heap.clear();
        int64_t sequence = 0;
        for (int64_t probe = 0; probe < effective_nprobe; ++probe) {
            const int64_t list = list_order[static_cast<size_t>(probe)];
            const int64_t begin = list_begin[list];
            const int64_t end = list_begin[list + 1];
            for (int64_t entry = begin; entry < end; ++entry) {
                Candidate candidate;
                candidate.distance =
                    detail::l2_squared(query, codes + entry * dimension, dimension);
                candidate.id = ids[entry];
                candidate.sequence = sequence++;
                if (static_cast<int64_t>(heap.size()) < k) {
                    heap.push_back(candidate);
                    std::push_heap(heap.begin(), heap.end(), better_candidate);
                } else if (better_candidate(candidate, heap.front())) {
                    std::pop_heap(heap.begin(), heap.end(), better_candidate);
                    heap.back() = candidate;
                    std::push_heap(heap.begin(), heap.end(), better_candidate);
                }
            }
        }
        std::sort(heap.begin(), heap.end(), better_candidate);

        // 3) 写出：有效候选升序在前，不够 k 个时尾部填 (-1, FLT_MAX)。
        float* const row_scores = score_data + row * k;
        int64_t* const row_labels = label_data + row * k;
        const int64_t hit_count = static_cast<int64_t>(heap.size());
        for (int64_t column = 0; column < k; ++column) {
            if (column < hit_count) {
                row_scores[column] = heap[static_cast<size_t>(column)].distance;
                row_labels[column] = heap[static_cast<size_t>(column)].id;
            } else {
                row_scores[column] = kMissingScore;
                row_labels[column] = kMissingId;
            }
        }
    }
    return {scores, labels};
}

}  // namespace rvc::index
