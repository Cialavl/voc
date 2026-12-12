module;
#include <torch/types.h>

export module rvc.training.parallel;
import std;
export import voc.compute.training;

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
}

namespace rvc::train {
std::vector<torch::Device> parse_training_devices(std::string_view value);
}

}
