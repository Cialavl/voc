export module rvc.training.amp_state;
import std;

// 跨层纯契约：RVC 手写 AMP GradScaler 的可恢复状态、合法性校验、恢复决策、纯状态转移，
// 以及 cpp_meta.amp_state 的纯字段映射。本模块只依赖 std，不引入 Torch / rvc.io，
// 供保存路径（train_checkpoint.cpp）、恢复路径（trainer.cpp）与无 GPU 单测共用。
//
// 持久化语义（与 docs/backend-refactor-iteration-1.md 2.10 一致）：
//   * enabled 是本次运行的精度决策，不随检查点持久化/恢复；
//   * 只有实际启用 AMP 的 G 检查点携带该状态；D 检查点、AMP 关闭、旧检查点无此状态；
//   * 读取到缺失状态（旧检查点/上次未启用 AMP）时保持 nullopt，继续用本次 init_scale；
//   * 本次未启用 AMP 时忽略已保存状态（即使其字段范围不合法），按 fp32 继续；
//   * 本次启用 AMP 且存在已保存状态时，必须通过恢复校验；损坏时报错中止，不静默回退。
//
// 统一校验契约：保存、恢复、恢复决策与单测都调用同一个 validate_amp_scaler_state。
// 当前实现固定 growth_interval = 2000，因此保存端也要求 growth_interval == 2000；
// 不再存在“保存接受但恢复拒绝”的状态。skipped_steps 上限为 kAmpMaxSkippedSteps，
// 状态转移按该上限饱和累加，恢复/推进 INT64_MAX 也不会溢出。

export extern "C++" {

namespace rvc::train {

inline constexpr double kAmpDefaultScale = 65536.0;
inline constexpr std::int64_t kAmpGrowthInterval = 2000;
/// skipped_steps 的防御性上限（累计因非有限梯度跳过的 step 数；超过 10^9 的训练不可现实，
/// 仅用于排除损坏检查点并保证 ++ 永不溢出）。状态转移在达到上限后饱和，不再增长。
inline constexpr std::int64_t kAmpMaxSkippedSteps = 1'000'000'000;

/// C++ 扩展：手写 AMP GradScaler 的可恢复状态（G 检查点 cpp_meta.amp_state）。
struct TrainAmpScalerState {
    double scale = kAmpDefaultScale;      ///< 当前 loss scale（有限且 >= 1）
    std::int64_t growth_tracker = 0;      ///< 当前增长窗口内连续成功的 step 数，[0, growth_interval)
    std::int64_t growth_interval = kAmpGrowthInterval;  ///< 连续成功多少步后 scale ×2（当前实现固定 2000）
    std::int64_t skipped_steps = 0;       ///< 累计因非有限梯度被跳过的 step 数，[0, kAmpMaxSkippedSteps]
};

/// 唯一的合法性校验（保存、恢复、恢复决策与单测共用）：
///   * scale 有限且 >= 1；
///   * expected_growth_interval > 0（当前实现固定 kAmpGrowthInterval=2000），且
///     state.growth_interval == expected_growth_interval；
///   * 0 <= growth_tracker < expected_growth_interval；
///   * 0 <= skipped_steps <= kAmpMaxSkippedSteps。
/// 保存端用默认 expected_growth_interval=2000；恢复端传当前实现的 growth_interval。
/// 通过返回空 expected，失败返回带原因的错误文本。
std::expected<void, std::string> validate_amp_scaler_state(
    const TrainAmpScalerState& state,
    std::int64_t expected_growth_interval = kAmpGrowthInterval);

/// 纯状态转移：按一步的“梯度是否非有限”推进 scaler（与旧 AmpGradScaler::update 同语义，
/// 但 skipped_steps 在 kAmpMaxSkippedSteps 饱和，永远不溢出）：
///   * found_inf=true ：scale = max(1.0, scale * 0.5)，growth_tracker = 0，skipped_steps + 1（饱和）；
///   * found_inf=false：growth_tracker + 1；达到 growth_interval 时 scale *= 2 并清零 tracker。
/// 不修改输入；调用方保证输入是合法状态（即通过 validate_amp_scaler_state）。
TrainAmpScalerState advance_amp_scaler_state(const TrainAmpScalerState& state, bool found_inf);

/// 恢复决策（纯函数，不修改 scaler）：
///   * saved 为空（旧检查点/上次未启用 AMP）→ 返回 nullopt（沿用本次 init_scale）；
///   * amp_enabled=false → 忽略已保存状态（即便是范围损坏的状态），返回 nullopt；
///   * amp_enabled=true 且 saved 有值 → 调用 validate_amp_scaler_state(saved,
///     current_growth_interval) 校验；合法返回该状态，非法返回错误文本（由调用方加
///     “恢复 AMP GradScaler 状态失败：”前缀）。
std::expected<std::optional<TrainAmpScalerState>, std::string> resolve_amp_scaler_restore(
    const std::optional<TrainAmpScalerState>& saved, bool amp_enabled,
    std::int64_t current_growth_interval = kAmpGrowthInterval);

/// cpp_meta.amp_state dict 的标量字段种类（与 rvc::io::Value / Python 内建标量对应）。
enum class AmpScalerFieldKind { Real, Integer };

/// 与 cpp_meta.amp_state 一一对应的单个字段；name 指向静态字符串字面量。
struct AmpScalerStateField {
    std::string_view name;
    AmpScalerFieldKind kind = AmpScalerFieldKind::Real;
    double real_value = 0.0;
    std::int64_t integer_value = 0;
};

/// 纯序列化辅助：按持久化顺序（scale、growth_tracker、growth_interval、skipped_steps）
/// 生成字段表。调用方负责写入自己的 dict 类型（scale 写实数，其余写整数）。
std::array<AmpScalerStateField, 4> amp_scaler_state_fields(const TrainAmpScalerState& state);

/// 纯反序列化辅助：从类 dict 值解析 amp_state，只做“必需字段齐全 + 标量类型正确”检查，
/// 不做取值范围校验（范围错误留给保存/恢复校验，保持旧检查点在 AMP 关闭时可被忽略）。
/// 下标 Dict 只需提供与 rvc::io::Value 相同的最小接口：
///   bool is_dict() const;
///   const Item* find(std::string_view) const;  // 缺失返回 nullptr
///   Item: bool is_int() const; bool is_double() const; std::int64_t as_int() const; double as_double() const;
/// 缺字段/类型不符返回与旧实现一致的错误文本；scale 同时接受实数与整数（旧 as_double 语义）。
template <class Dict>
std::expected<TrainAmpScalerState, std::string> decode_amp_scaler_state(const Dict& value) {
    constexpr const char* what = "训练检查点 cpp_meta.amp_state";
    if (!value.is_dict()) {
        return std::unexpected(std::string(what) + " 不是 dict");
    }
    TrainAmpScalerState state;
    const auto* scale = value.find("scale");
    if (scale == nullptr) {
        return std::unexpected(std::string(what) + " 缺少字段：scale");
    }
    if (scale->is_double()) {
        state.scale = scale->as_double();
    } else if (scale->is_int()) {
        state.scale = static_cast<double>(scale->as_int());
    } else {
        return std::unexpected("cpp_meta.amp_state.scale 不是数值");
    }
    const auto read_integer = [&](std::string_view key, const char* label,
                                  std::int64_t& target) -> std::expected<void, std::string> {
        const auto* field = value.find(key);
        if (field == nullptr) {
            return std::unexpected(std::string(what) + " 缺少字段：" + std::string(key));
        }
        if (!field->is_int()) {
            return std::unexpected(std::string(label) + " 不是整数");
        }
        target = field->as_int();
        return {};
    };
    if (auto result = read_integer("growth_tracker", "cpp_meta.amp_state.growth_tracker",
                                   state.growth_tracker);
        !result) {
        return std::unexpected(result.error());
    }
    if (auto result = read_integer("growth_interval", "cpp_meta.amp_state.growth_interval",
                                   state.growth_interval);
        !result) {
        return std::unexpected(result.error());
    }
    if (auto result = read_integer("skipped_steps", "cpp_meta.amp_state.skipped_steps",
                                   state.skipped_steps);
        !result) {
        return std::unexpected(result.error());
    }
    return state;
}

} // namespace rvc::train

} // export extern "C++"
