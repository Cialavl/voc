module;
#include <torch/torch.h>

#include <cstddef>

module gsv.training.dataset.storage;
import std;
import gsv.training.api_types;

extern "C++" {
namespace gsv::train {
namespace {

// 官方 _bisect（data_utils.py:1055-1068）：boundaries[i] < x <= boundaries[i+1] -> i，否则 -1
int bisect_bucket(const std::vector<std::int64_t>& boundaries, std::int64_t length) {
    int lo = 0;
    int hi = static_cast<int>(boundaries.size()) - 1;
    while (hi > lo) {
        const int mid = (hi + lo) / 2;
        if (boundaries[static_cast<std::size_t>(mid)] < length &&
            length <= boundaries[static_cast<std::size_t>(mid) + 1]) {
            return mid;
        }
        if (length <= boundaries[static_cast<std::size_t>(mid)]) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    return -1;
}

std::vector<std::size_t> randperm_indices(std::int64_t count, at::Generator& generator) {
    std::vector<std::size_t> indices;
    if (count <= 0) return indices;
    const torch::Tensor permutation = at::randperm(count, generator);
    indices.reserve(static_cast<std::size_t>(count));
    const auto accessor = permutation.accessor<std::int64_t, 1>();
    for (std::int64_t i = 0; i < count; ++i) {
        indices.push_back(static_cast<std::size_t>(accessor[i]));
    }
    return indices;
}

}  // namespace

BucketSamplerResult build_bucket_batches(const std::vector<std::int64_t>& lengths,
                                         const BucketSamplerOptions& options) {
    if (options.batch_size <= 0) throw std::invalid_argument("bucket sampler 需要 batch_size >= 1");
    if (options.num_replicas <= 0 || options.rank < 0 || options.rank >= options.num_replicas) {
        throw std::invalid_argument("bucket sampler 的 num_replicas/rank 无效");
    }
    std::vector<std::int64_t> boundaries = options.boundaries;
    if (boundaries.size() < 2) throw std::invalid_argument("bucket sampler 至少需要 2 个 boundaries");
    BucketSamplerResult result;

    std::vector<std::vector<std::size_t>> buckets(boundaries.size() - 1);
    for (std::size_t i = 0; i < lengths.size(); ++i) {
        const int index = bisect_bucket(boundaries, lengths[i]);
        if (index < 0) {
            result.dropped.push_back(i);
            continue;
        }
        buckets[static_cast<std::size_t>(index)].push_back(i);
    }
    // 官方：从后往前删空桶，同时删对应 boundary（不影响非空桶的顺序/分界）
    for (int i = static_cast<int>(buckets.size()) - 1; i >= 0; --i) {
        if (buckets[static_cast<std::size_t>(i)].empty()) {
            buckets.erase(buckets.begin() + i);
            boundaries.erase(boundaries.begin() + i + 1);
        }
    }
    const auto total_batch_size =
        static_cast<std::int64_t>(options.num_replicas) * static_cast<std::int64_t>(options.batch_size);
    std::vector<std::int64_t> num_samples_per_bucket;
    num_samples_per_bucket.reserve(buckets.size());
    for (const auto& bucket : buckets) {
        const auto size = static_cast<std::int64_t>(bucket.size());
        const auto remainder = (total_batch_size - (size % total_batch_size)) % total_batch_size;
        num_samples_per_bucket.push_back(size + remainder);
        result.bucket_sizes.push_back(size);
    }

    // torch.Generator(manual_seed(epoch))：官方 g = torch.Generator(); g.manual_seed(self.epoch)
    at::Generator generator = at::detail::createCPUGenerator(
        static_cast<std::uint64_t>(options.epoch < 0 ? 0 : options.epoch));

    std::vector<std::vector<std::size_t>> batches;
    for (std::size_t i = 0; i < buckets.size(); ++i) {
        const auto len_bucket = static_cast<std::int64_t>(buckets[i].size());
        std::vector<std::size_t> ids = options.shuffle
                                           ? randperm_indices(len_bucket, generator)
                                           : [&] {
                                                 std::vector<std::size_t> ordered;
                                                 ordered.reserve(static_cast<std::size_t>(len_bucket));
                                                 for (std::int64_t j = 0; j < len_bucket; ++j) {
                                                     ordered.push_back(static_cast<std::size_t>(j));
                                                 }
                                                 return ordered;
                                             }();
        const auto num_samples_bucket = num_samples_per_bucket[i];
        const auto remainder = num_samples_bucket - len_bucket;
        // 官方：ids + ids * (rem // len) + ids[:rem % len]（rem 一定整除 len 之外额外复制）
        const std::vector<std::size_t> ids_base = ids;
        for (std::int64_t copy = 0; copy < remainder / len_bucket; ++copy) {
            ids.insert(ids.end(), ids_base.begin(), ids_base.end());
        }
        ids.insert(ids.end(), ids_base.begin(),
                   ids_base.begin() + static_cast<std::ptrdiff_t>(remainder % len_bucket));
        // 官方：ids_bucket = ids_bucket[self.rank :: self.num_replicas]
        std::vector<std::size_t> local;
        local.reserve(ids.size() / static_cast<std::size_t>(options.num_replicas) + 1);
        for (std::size_t pos = static_cast<std::size_t>(options.rank); pos < ids.size();
             pos += static_cast<std::size_t>(options.num_replicas)) {
            local.push_back(ids[pos]);
        }
        for (std::size_t j = 0; j + static_cast<std::size_t>(options.batch_size) <= local.size();
             j += static_cast<std::size_t>(options.batch_size)) {
            std::vector<std::size_t> batch;
            batch.reserve(static_cast<std::size_t>(options.batch_size));
            for (std::size_t k = 0; k < static_cast<std::size_t>(options.batch_size); ++k) {
                const std::size_t bucket_index = local[j + k];
                batch.push_back(buckets[i][bucket_index]);
            }
            batches.push_back(std::move(batch));
        }
    }
    if (options.shuffle && batches.size() > 1) {
        const std::vector<std::size_t> order = randperm_indices(static_cast<std::int64_t>(batches.size()), generator);
        std::vector<std::vector<std::size_t>> shuffled;
        shuffled.reserve(batches.size());
        for (const std::size_t index : order) shuffled.push_back(std::move(batches[index]));
        batches = std::move(shuffled);
    }
    result.batches = std::move(batches);
    return result;
}

}  // namespace gsv::train
} // extern "C++"
