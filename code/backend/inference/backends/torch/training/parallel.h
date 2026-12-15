#pragma once
// Backend-private Torch DDP helpers shared by model training code.
// Kept as a plain header (not a C++ module interface): torch::Tensor/Device
// types stay inside the Torch training backend implementation.
#include <torch/types.h>

#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace voc::torch_backend {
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

std::vector<torch::Device> parse_training_devices(std::string_view value);
}
