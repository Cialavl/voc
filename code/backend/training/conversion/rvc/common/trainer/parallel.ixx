module;
#include <torch/types.h>

export module rvc.training.parallel;
import std;

export extern "C++" {

namespace rvc::train::detail {
// One synchronous replica per device. A failed rank releases every pending collective.
class ReplicaGroup {
public:
    explicit ReplicaGroup(std::size_t count) : slots_(count) {}
    std::size_t size() const { return slots_.size(); }
    void begin_init(std::size_t rank);
    void finish_init();
    void cancel(std::string reason);
    void exchange(std::size_t rank, const std::vector<torch::Tensor>& parameters, bool gradients);
private:
    std::vector<std::vector<torch::Tensor>> slots_;
    std::mutex mutex_;
    std::condition_variable ready_;
    std::size_t arrived_ = 0, generation_ = 0, next_init_ = 0;
    bool gradients_ = false;
    std::string failure_;
};

class BucketSampler {
public:
    BucketSampler(const std::vector<std::int64_t>& lengths, std::size_t ranks, std::size_t local_batch);
    std::size_t steps() const { return steps_; }
    std::vector<std::size_t> order(std::size_t rank, int epoch) const;
private:
    std::vector<std::vector<std::size_t>> buckets_;
    std::size_t ranks_, batch_, steps_ = 0;
};
}

namespace rvc::train {
std::vector<torch::Device> parse_training_devices(std::string_view value);
}

}
