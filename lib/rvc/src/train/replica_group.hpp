#pragma once

#include <torch/types.h>
#include <condition_variable>
#include <mutex>
#include <string>
#include <vector>

namespace rvc::train::detail {
// One synchronous replica per device. A failed rank releases every pending collective.
class ReplicaGroup {
public:
    explicit ReplicaGroup(size_t count) : slots_(count) {}
    size_t size() const { return slots_.size(); }
    void begin_init(size_t rank);
    void finish_init();
    void cancel(std::string reason);
    void exchange(size_t rank, const std::vector<torch::Tensor>& parameters, bool gradients);
private:
    std::vector<std::vector<torch::Tensor>> slots_;
    std::mutex mutex_;
    std::condition_variable ready_;
    size_t arrived_ = 0, generation_ = 0, next_init_ = 0;
    bool gradients_ = false;
    std::string failure_;
};

class BucketSampler {
public:
    BucketSampler(const std::vector<int64_t>& lengths, size_t ranks, size_t local_batch);
    size_t steps() const { return steps_; }
    std::vector<size_t> order(size_t rank, int epoch) const;
private:
    std::vector<std::vector<size_t>> buckets_;
    size_t ranks_, batch_, steps_ = 0;
};
}

namespace rvc::train {
std::vector<torch::Device> parse_training_devices(std::string_view value);
}
