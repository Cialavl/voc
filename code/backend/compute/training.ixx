export module voc.compute.training;
import std;

export extern "C++" {
namespace rvc::train::detail {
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
}

export namespace voc::compute {
enum class Update { Accumulate, Generator, DiscriminatorThenGenerator };
enum class EpochEnd { Completed, Limit, Cancelled, Failed };
struct Batch {
    std::size_t index;
    Update update;
};
struct Metrics {
    double loss = 0;
    bool failed = false;
};
struct EpochPlan {
    std::size_t batches;
    std::int64_t completed = 0;
    std::int64_t limit = 0;
    int accumulation = 0;
    bool adversarial = false;
};

// run_epoch borrows both callbacks until it returns. A batch index is local to this
// epoch. The session owns all native tensors, gradients, and optimizer state.
// Accumulate defers the update without flushing at epoch end. An adversarial
// step submits D then G and updates the scaler once. Stop is checked between
// batches. A failed submission publishes no metric. Exceptions unwind the session.
using Step = std::function<Metrics(Batch)>;
using Observer = std::function<void(std::size_t, const Metrics&)>;
EpochEnd run_epoch(EpochPlan plan, std::stop_token stop, const Step& step, const Observer& observe = {});
bool save_epoch(std::int64_t epoch, int interval, bool final_epoch = false);
double decay_factor(double decay, int periods);
}
