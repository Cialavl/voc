module;
#include <stdint.h>
module voc.compute.training;
import std;
import voc.compute.runtime;

extern "C++" {
namespace rvc::train::detail {
BucketSampler::BucketSampler(const std::vector<int64_t>& lengths, size_t ranks, size_t local_batch)
    : buckets_(8), ranks_(ranks), batch_(local_batch) {
    if (!ranks || !local_batch) throw std::invalid_argument("DDP rank 或 batch 为零");
    for (size_t i = 0; i < lengths.size(); ++i) {
        auto length = lengths[i];
        if (length > 100 && length <= 900) buckets_[(length-101)/100].push_back(i);
    }
    std::erase_if(buckets_, [](const auto& bucket) { return bucket.empty(); });
    const size_t global = ranks * batch_;
    for (const auto& bucket : buckets_) steps_ += (bucket.size() + global - 1) / global;
    if (!steps_) throw std::invalid_argument("DDP 分桶没有长度在 (100, 900] 的训练样本");
}

std::vector<size_t> BucketSampler::order(size_t rank, int epoch) const {
    voc::compute::Permutations gen(static_cast<uint64_t>(epoch));
    std::vector<size_t> local;
    const size_t global = ranks_*batch_;
    for (const auto& bucket : buckets_) {
        const auto indices = gen.next(bucket.size());
        const size_t padded = (bucket.size() + global - 1) / global * global;
        for (size_t i=rank; i<padded; i+=ranks_) local.push_back(bucket[indices[i%bucket.size()]]);
    }
    const auto permutation = gen.next(steps_);
    std::vector<size_t> result;
    result.reserve(local.size());
    for (size_t i=0; i<steps_; ++i) {
        auto begin = local.begin() + permutation[i] * batch_;
        result.insert(result.end(), begin, begin+batch_);
    }
    return result;
}
} // namespace rvc::train::detail
}
