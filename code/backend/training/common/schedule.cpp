module voc.compute.training;
import std;

namespace voc::compute {
EpochEnd run_epoch(EpochPlan plan, std::stop_token stop, const Step& step, const Observer& observe) {
    const auto reached_limit = [&] { return plan.limit > 0 && plan.completed >= plan.limit; };
    for (std::size_t i = 0; i < plan.batches; ++i) {
        if (stop.stop_requested()) return EpochEnd::Cancelled;
        if (reached_limit()) return EpochEnd::Limit;
        // S1 uses the zero-based batch index and carries pending gradients across epochs.
        auto update = plan.adversarial ? Update::DiscriminatorThenGenerator : Update::Generator;
        if (plan.accumulation > 0 && (i == 0 || i % plan.accumulation != 0)) update = Update::Accumulate;
        const auto metrics = step({i, update});
        if (metrics.failed) return EpochEnd::Failed;
        ++plan.completed;
        if (observe) observe(i, metrics);
        if (reached_limit()) return EpochEnd::Limit;
    }
    return stop.stop_requested() ? EpochEnd::Cancelled : EpochEnd::Completed;
}

bool save_epoch(std::int64_t epoch, int interval, bool final_epoch) {
    return final_epoch || interval <= 1 || epoch % interval == 0;
}

double decay_factor(double decay, int periods) {
    return std::pow(decay, static_cast<double>(periods));
}
}
