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

}  // namespace gsv::train
}
