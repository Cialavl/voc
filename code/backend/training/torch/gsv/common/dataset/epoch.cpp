module voc.compute.gsv.manifest;
import std;

extern "C++" {
namespace gsv::train {
namespace {
BatchIndices shard_batches(const std::vector<std::size_t>& order, int batch, SamplerRank rank) {
    BatchIndices batches;
    if (order.empty()) return batches;
    // Pad by repeating the first indices, then select rank::world.
    const auto count = (order.size() + rank.count - 1) / rank.count;
    for (std::size_t i = 0; i < count; ++i) {
        if (i % batch == 0) batches.emplace_back();
        batches.back().push_back(order[(rank.index + i * rank.count) % order.size()]);
    }
    return batches;
}
}

BatchIndices s1_batches(std::vector<std::size_t> order, std::span<const std::int64_t> lengths,
                        int batch, int epoch, SamplerRank rank, std::mt19937& rng) {
    rank.validate(batch);
    if (rank.count == 1) {
        std::shuffle(order.begin(), order.end(), rng);
        return shard_batches(order, batch, rank);
    }
    // Every rank uses the same bucket permutation. A bucket spans two seconds at 25 Hz.
    std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) { return lengths[a] < lengths[b]; });
    std::mt19937 sampler_rng(epoch);
    std::size_t begin = 0;
    std::int64_t boundary = 50;
    for (std::size_t i = 0; i < order.size(); ++i) {
        if (lengths[order[i]] >= boundary) {
            std::shuffle(order.begin() + begin, order.begin() + i, sampler_rng);
            begin = i;
            boundary += 50;
        }
    }
    std::shuffle(order.begin() + begin, order.end(), sampler_rng);
    BatchIndices batches;
    const auto global_batch = batch * rank.count;
    for (std::size_t i = 0; i < order.size(); i += global_batch)
        batches.emplace_back(order.begin() + i, order.begin() + std::min(order.size(), i + global_batch));
    std::shuffle(batches.begin(), batches.end(), sampler_rng);
    order.clear();
    for (const auto& group : batches) order.insert(order.end(), group.begin(), group.end());
    return shard_batches(order, batch, rank);
}

BatchIndices sequential_batches(std::vector<std::size_t>& order, bool shuffle, int batch,
                                SamplerRank rank, std::mt19937& rng) {
    rank.validate(batch);
    if (shuffle) std::shuffle(order.begin(), order.end(), rng);
    else std::sort(order.begin(), order.end());
    return shard_batches(order, batch, rank);
}
} // namespace gsv::train
}
