module gsv.training.gpt;
import std;

extern "C++" {
namespace gsv::train {
ScaledAdamOptions scaled_adam_options(const S1FinetuneOptions& options) {
    ScaledAdamOptions optimizer_options;
    optimizer_options.lr = options.lr;
    optimizer_options.beta1 = options.beta1;
    optimizer_options.beta2 = options.beta2;
    optimizer_options.clipping_scale = options.clipping_scale;
    optimizer_options.scalar_lr_scale = options.scalar_lr_scale;
    optimizer_options.eps = options.eps;
    optimizer_options.param_min_rms = options.param_min_rms;
    optimizer_options.param_max_rms = options.param_max_rms;
    optimizer_options.scalar_max = options.scalar_max;
    optimizer_options.size_update_period = options.size_update_period;
    optimizer_options.clipping_update_period = options.clipping_update_period;
    return optimizer_options;
}

std::optional<WarmupCosineSchedule> make_lr_schedule(const S1FinetuneOptions& options) {
    if (options.lr_mode == S1LrScheduleMode::kOfficialQuirk) return std::nullopt;
    WarmupCosineOptions schedule_options;
    schedule_options.init_lr = options.lr_init;
    schedule_options.peak_lr = options.lr;
    schedule_options.end_lr = options.lr_end;
    schedule_options.warmup_steps = options.warmup_steps;
    schedule_options.total_steps = options.decay_steps;
    return WarmupCosineSchedule(schedule_options);
}

double next_learning_rate(const S1FinetuneOptions& options, std::optional<WarmupCosineSchedule>& schedule) {
    return schedule ? schedule->step() : options.lr_quirk;
}

// ============================================================================
// WarmupCosineSchedule
// ============================================================================
double WarmupCosineSchedule::lr_at(std::int64_t step) const {
    // 逐字对应仓库 step() 里被 "锁定 0.002" 覆盖之前的计算部分
    if (step < options_.warmup_steps) {
        return options_.init_lr +
               (options_.peak_lr - options_.init_lr) / static_cast<double>(options_.warmup_steps) *
                   static_cast<double>(step);
    }
    if (step > options_.total_steps) {
        return options_.end_lr;
    }
    const double decay_ratio =
        static_cast<double>(step - options_.warmup_steps) / static_cast<double>(options_.total_steps - options_.warmup_steps);
    if (decay_ratio < 0.0 || decay_ratio > 1.0) {
        throw std::runtime_error("WarmupCosineSchedule: decay_ratio 超出 [0,1]，请检查 warmup/total 设置");
    }
    const double coeff = 0.5 * (1.0 + std::cos(std::numbers::pi * decay_ratio));
    return options_.end_lr + coeff * (options_.peak_lr - options_.end_lr);
}

double WarmupCosineSchedule::step() {
    const double lr = lr_at(current_step_);
    ++current_step_;
    return lr;
}

// ============================================================================
// R07：S1 有效参数更新预检/统计
// ============================================================================
S1UpdateOutcome plan_s1_updates(const S1UpdatePlan& plan) {
    S1UpdateOutcome outcome;
    const std::int64_t epochs = std::max<std::int64_t>(0, plan.epochs_remaining);
    const std::int64_t batches = std::max<std::int64_t>(0, plan.batches_per_epoch);
    const std::int64_t accumulation = std::max<std::int64_t>(1, plan.accumulation_steps);
    std::int64_t completed = std::max<std::int64_t>(0, plan.batches_before);
    const std::int64_t limit = plan.max_steps;
    const auto reached_limit = [&] { return limit > 0 && completed >= limit; };
    bool stopped = false;
    for (std::int64_t epoch = 0; epoch < epochs && !stopped; ++epoch) {
        for (std::int64_t index = 0; index < batches; ++index) {
            // 与 voc::compute::run_epoch 的判定逐一对应：每轮 0 基下标，reached_limit 在 step 前与
            // 每个 batch 完成后各检查一次（达到上限立即结束，不再处理后续 batch）。
            if (reached_limit()) { stopped = true; break; }
            const bool updates = index > 0 && index % accumulation == 0;
            ++completed;
            ++outcome.batches_processed;
            if (updates) {
                ++outcome.planned_updates;
                outcome.effective_updates = outcome.planned_updates;
                outcome.pending_gradients = 0;
            } else {
                ++outcome.pending_gradients;
            }
            if (reached_limit()) { stopped = true; break; }
        }
    }
    return outcome;
}

S1UpdateOutcome summarize_s1_updates(std::int64_t batches_processed, std::int64_t effective_updates,
                                     std::int64_t skipped_updates, std::int64_t pending_gradients) noexcept {
    S1UpdateOutcome outcome;
    outcome.batches_processed = std::max<std::int64_t>(0, batches_processed);
    outcome.effective_updates = std::max<std::int64_t>(0, effective_updates);
    outcome.skipped_updates = std::max<std::int64_t>(0, skipped_updates);
    outcome.pending_gradients = std::max<std::int64_t>(0, pending_gradients);
    outcome.planned_updates = outcome.effective_updates + outcome.skipped_updates;
    return outcome;
}

std::optional<S1UpdateOutcome> account_s1_update_skips(S1UpdateOutcome planned, std::int64_t skipped_updates) {
    if (skipped_updates < 0 || skipped_updates > planned.planned_updates) return std::nullopt;
    planned.skipped_updates = skipped_updates;
    planned.effective_updates = planned.planned_updates - skipped_updates;
    return planned;
}

bool s1_deliverable_weights_allowed(const S1UpdateOutcome& outcome) noexcept {
    return outcome.effective_updates > 0;
}

}  // namespace gsv::train
}
