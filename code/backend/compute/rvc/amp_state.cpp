module rvc.training.amp_state;
import std;

extern "C++" {
namespace rvc::train {

std::expected<void, std::string> validate_amp_scaler_state(const TrainAmpScalerState& state,
                                                           std::int64_t expected_growth_interval) {
    if (!std::isfinite(state.scale) || state.scale < 1.0) {
        return std::unexpected("AMP scale 无效（需有限且 >= 1）：" + std::to_string(state.scale));
    }
    if (expected_growth_interval <= 0) {
        return std::unexpected(std::format("AMP 当前 growth_interval 非法：{}（需 > 0）",
                                           expected_growth_interval));
    }
    // 当前实现固定增长窗口；期望值不一致（含 <= 0 的损坏值）一律拒绝，
    // 保存与恢复共用同一判定，避免可保存但不可恢复的状态。
    if (state.growth_interval != expected_growth_interval) {
        return std::unexpected(std::format("AMP growth_interval 不一致（检查点 {} vs 当前实现 {}）",
                                           state.growth_interval, expected_growth_interval));
    }
    if (state.growth_tracker < 0 || state.growth_tracker >= expected_growth_interval) {
        return std::unexpected(std::format("AMP growth_tracker 越界：{}（有效范围 [0, {}））",
                                           state.growth_tracker, expected_growth_interval));
    }
    if (state.skipped_steps < 0) {
        return std::unexpected(std::format("AMP skipped_steps 非法：{}（需 >= 0）",
                                           state.skipped_steps));
    }
    if (state.skipped_steps > kAmpMaxSkippedSteps) {
        return std::unexpected(std::format("AMP skipped_steps 超出上限：{}（上限 {}）",
                                           state.skipped_steps, kAmpMaxSkippedSteps));
    }
    return {};
}

TrainAmpScalerState advance_amp_scaler_state(const TrainAmpScalerState& state, bool found_inf) {
    TrainAmpScalerState next = state;
    if (found_inf) {
        next.scale = std::max(1.0, state.scale * 0.5);
        next.growth_tracker = 0;
        // 饱和累加：达到上限（或任何 >= 上限的损坏输入，包括 INT64_MAX）后不再增长，
        // 避免 ++ 有符号溢出。
        next.skipped_steps = state.skipped_steps >= kAmpMaxSkippedSteps - 1
                                 ? kAmpMaxSkippedSteps
                                 : state.skipped_steps + 1;
        return next;
    }
    if (state.growth_interval > 0 && state.growth_tracker >= 0 &&
        state.growth_tracker < state.growth_interval - 1) {
        next.growth_tracker = state.growth_tracker + 1;
        return next;
    }
    // 窗口内连续成功达到 growth_interval：scale 翻倍（饱和到最大有限值，保持状态合法）。
    next.scale = state.scale > std::numeric_limits<double>::max() / 2.0
                     ? std::numeric_limits<double>::max()
                     : state.scale * 2.0;
    next.growth_tracker = 0;
    return next;
}

std::expected<std::optional<TrainAmpScalerState>, std::string> resolve_amp_scaler_restore(
    const std::optional<TrainAmpScalerState>& saved, bool amp_enabled,
    std::int64_t current_growth_interval) {
    // 旧检查点/上次未启用 AMP：保持 nullopt，继续使用本次 init_scale。
    if (!amp_enabled || !saved.has_value()) {
        return std::optional<TrainAmpScalerState>{};
    }
    auto valid = validate_amp_scaler_state(*saved, current_growth_interval);
    if (!valid) {
        return std::unexpected(valid.error());
    }
    return *saved;
}

std::array<AmpScalerStateField, 4> amp_scaler_state_fields(const TrainAmpScalerState& state) {
    return {
        AmpScalerStateField{"scale", AmpScalerFieldKind::Real, state.scale, 0},
        AmpScalerStateField{"growth_tracker", AmpScalerFieldKind::Integer, 0.0, state.growth_tracker},
        AmpScalerStateField{"growth_interval", AmpScalerFieldKind::Integer, 0.0,
                            state.growth_interval},
        AmpScalerStateField{"skipped_steps", AmpScalerFieldKind::Integer, 0.0, state.skipped_steps},
    };
}

} // namespace rvc::train
} // extern "C++"
