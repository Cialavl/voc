#pragma once
// Backend-private GSV training AMP primitives and rank orchestration.
// Kept as a plain header (not a module interface): torch/ATen/c10 types stay
// inside the Torch training backend implementation. run_training_ranks is
// generic over the business option/control types and receives the few
// business-specific operations through a caller-supplied Hooks object, so this
// header can be included from the global module fragment of Torch training TUs.
#include <ATen/autocast_mode.h>
#include <ATen/ops/_amp_foreach_non_finite_check_and_unscale.h>
#include <torch/types.h>
#include <torch/torch.h>
#include <c10/core/DeviceGuard.h>
#include <ATen/Context.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "backend/inference/backends/torch/training/parallel.h"

// ============================================================================
// gsv_cpp —— src/train/amp_ops.hpp
//
// AMP 运行期原语（本头文件 include torch，只能被训练 .cpp / 测试 include）：
//   * GradScaler         —— torch.cuda.amp.GradScaler 的最小等价实现
//                           （init_scale=2^16 / growth_factor=2 / backoff=0.5 / growth_interval=2000）
//   * ScopedAmpAutocast  —— 官方 autocast(enabled=True) 的 RAII（CUDA fp16）
// 口径说明：官方 S2 只在 forward + loss 外套 autocast，backward 在 autocast 外；
// 反缩放/check-inf/skip-step 由 GradScaler 负责，与 PyTorch 实现一致。
// ============================================================================

namespace gsv::train {

// torch.cuda.amp.GradScaler 的 C++ 等价（简化版：单设备、只处理浮点梯度）
class GradScaler {
public:
    explicit GradScaler(bool enabled) : enabled_(enabled) {}

    [[nodiscard]] bool enabled() const { return enabled_; }

    // 运行期禁用（用于「训练图不兼容 autocast」的自动回退：例如 JIT 图内 fp32 mask 常量
    // 在 autocast 下被转 half 后溢出。调用后 scale()/unscale()/update() 全部变 no-op。）
    void disable() { enabled_ = false; }
    [[nodiscard]] float scale_value() const { return scale_value_; }
    [[nodiscard]] std::int64_t growth_tracker() const { return growth_tracker_; }
    void restore_scale(float scale, std::int64_t tracker) {
        if (!(scale >= 1.0f) || !std::isfinite(scale) || tracker < 0 || tracker >= kGrowthInterval)
            throw std::invalid_argument("invalid checkpoint AMP scale");
        scale_value_ = scale;
        growth_tracker_ = tracker;
    }
    [[nodiscard]] std::int64_t steps() const { return steps_; }
    [[nodiscard]] std::int64_t skipped_steps() const { return skipped_steps_; }

    // 返回 loss * scale；enabled=false 时原样返回
    torch::Tensor scale(const torch::Tensor& loss) const {
        if (!enabled_) return loss;
        return loss * static_cast<double>(scale_value_);
    }

    // 反缩放所有有梯度的参数（原地），并检查 inf/nan。
    // 返回值：true = 发现 inf/nan（调用方应跳过本次 optimizer.step()）。
    //
    // 实现：用 PyTorch autocast 训练自带的 foreach AMP 内核
    //   at::_amp_foreach_non_finite_check_and_unscale_(grads, found_inf, inv_scale)
    // 一次内核完成「逐张量查 inf/nan + 整体除以 scale」，只在最后 found_inf.item() 同步一次。
    // （早期实现逐张量 torch::isfinite(g).all().item<bool>()，251 个可训练张量的 S2 每步要
    //   250+ 次 GPU 同步，实测把 CUDA fp16 训练拖慢 ~30%；这里改为官方同款实现。）
    bool unscale(const std::vector<torch::Tensor>& parameters) {
        if (!enabled_) return false;
        found_inf_ = false;
        std::vector<torch::Tensor> gradients;
        gradients.reserve(parameters.size());
        for (const torch::Tensor& parameter : parameters) {
            const torch::Tensor gradient = parameter.grad();
            if (!gradient.defined() || !gradient.is_floating_point()) continue;
            gradients.push_back(gradient);
        }
        if (gradients.empty()) {
            return false;
        }
        const torch::TensorOptions options = gradients.front().options().dtype(torch::kFloat32);
        torch::Tensor found_inf = torch::zeros({1}, options);
        const torch::Tensor inv_scale = torch::full({1}, 1.0 / static_cast<double>(scale_value_), options);
        at::_amp_foreach_non_finite_check_and_unscale_(gradients, found_inf, inv_scale);
        found_inf_ = found_inf.item<float>() != 0.0f;
        return found_inf_;
    }

    // 每个 optimizer.step() 之后调用一次：inf -> scale 减半；连续 2000 次正常 -> scale 翻倍
    void update() {
        if (!enabled_) return;
        if (found_inf_) {
            scale_value_ *= kBackoffFactor;
            if (scale_value_ < 1.0f) scale_value_ = 1.0f;
            growth_tracker_ = 0;
            ++skipped_steps_;
            found_inf_ = false;
            return;
        }
        ++growth_tracker_;
        if (growth_tracker_ >= kGrowthInterval) {
            scale_value_ *= kGrowthFactor;
            growth_tracker_ = 0;
        }
        ++steps_;
    }

private:
    static constexpr float kGrowthFactor = 2.0f;
    static constexpr float kBackoffFactor = 0.5f;
    static constexpr std::int64_t kGrowthInterval = 2000;

    bool enabled_ = false;
    float scale_value_ = 65536.0f;
    std::int64_t growth_tracker_ = 0;
    bool found_inf_ = false;
    std::int64_t steps_ = 0;
    std::int64_t skipped_steps_ = 0;
};

// 非有限梯度诊断（仅日志用）：返回最多 max_names 个「grad 含 inf/nan」的参数名。
// GradScaler 检测到非有限梯度（本次 step 被跳过）时调用，用于把「哪一层先溢出」写进日志，
// 便于定位训练图里残留的 fp16 不安全算子（正常训练路径不额外做任何 GPU 同步）。
inline std::vector<std::string> find_non_finite_gradients(
    const std::vector<std::pair<std::string, torch::Tensor>>& named_parameters, std::size_t max_names = 8) {
    std::vector<std::string> result;
    for (const auto& entry : named_parameters) {
        if (result.size() >= max_names) break;
        const torch::Tensor& parameter = entry.second;
        const torch::Tensor gradient = parameter.grad();
        if (!gradient.defined() || !gradient.is_floating_point()) continue;
        if (!torch::isfinite(gradient).all().item<bool>()) {
            result.push_back(entry.first);
        }
    }
    return result;
}

// autocast RAII：构造时按官方 autocast(enabled=True) 打开 CUDA fp16 autocast，
// 析构恢复进入前的状态（不改变调用方后续的 autocast 语义）。
class ScopedAmpAutocast {
public:
    explicit ScopedAmpAutocast(bool enabled) {
        if (!enabled) return;
        active_ = true;
        previous_enabled_ = at::autocast::is_autocast_enabled(at::kCUDA);
        previous_dtype_ = at::autocast::get_autocast_dtype(at::kCUDA);
        at::autocast::set_autocast_dtype(at::kCUDA, at::kHalf);
        at::autocast::set_autocast_enabled(at::kCUDA, true);
        // increment/decrement_nesting 负责把 Autocast dispatch key 加入/移出 TLS key set
        at::autocast::increment_nesting();
    }
    ~ScopedAmpAutocast() {
        if (!active_) return;
        if (at::autocast::decrement_nesting() == 0) {
            at::autocast::clear_cache();
        }
        at::autocast::set_autocast_enabled(at::kCUDA, previous_enabled_);
        at::autocast::set_autocast_dtype(at::kCUDA, previous_dtype_);
    }
    ScopedAmpAutocast(const ScopedAmpAutocast&) = delete;
    ScopedAmpAutocast& operator=(const ScopedAmpAutocast&) = delete;

private:
    bool active_ = false;
    bool previous_enabled_ = false;
    at::ScalarType previous_dtype_ = at::kHalf;
};

}  // namespace gsv::train

namespace gsv::train {
struct TrainingRank {
    voc::torch_backend::ReplicaGroup* group = nullptr;
    std::size_t index = 0;
    torch::Device device = torch::kCPU;

    void initialize(const std::vector<torch::Tensor>& params) const {
        if (!group) return;
        group->finish_init();
        group->exchange(index, params, false);
    }
    void gradients(const std::vector<torch::Tensor>& params) const {
        if (group) group->exchange(index, params, true);
    }
    void seed_device(std::uint64_t seed) const {
        auto generator = at::globalContext().defaultGenerator(device);
        std::lock_guard lock(generator.mutex());
        generator.set_current_seed(seed + index);
    }
    bool any(bool value) const {
        if (!group) return value;
        auto t = torch::zeros({1});
        t.mutable_grad() = torch::tensor({value ? 1.f : 0.f});
        group->exchange(index,{t},true);
        return t.grad().item<float>() != 0;
    }
    double leader_value(double value) const {
        if (!group) return value;
        auto tensor = torch::tensor(value,torch::kDouble);
        group->exchange(index,{tensor},false);
        return tensor.item<double>();
    }
};

// Hooks: caller-supplied bridge for the few business-layer operations this generic
// driver needs: bool amp_forced_on(amp), void disable_amp(Options&), void
// log_rank(std::size_t index, std::size_t count, const torch::Device&), int
// cancelled_status().
template<class Options, class Control, class Run, class Hooks>
int run_training_ranks(const Options& options, const Control& control, Run run, Hooks hooks) {
    if (options.devices.empty())
        return run(options, control, TrainingRank{nullptr, 0, torch::Device(options.cuda ? torch::kCUDA : torch::kCPU)});
    auto devices = voc::torch_backend::parse_training_devices(options.devices);
    if (devices.size() == 1) {
        auto local = options;
        local.cuda = devices[0].is_cuda();
        c10::OptionalDeviceGuard active_device;
        if (local.cuda) active_device.reset_device(devices[0]);
        return run(local, control, TrainingRank{nullptr, 0, devices[0]});
    }
    voc::torch_backend::ReplicaGroup group(devices.size());
    std::stop_callback cancel(control.stop, [&] { group.cancel("训练已取消"); });
    const bool all_cuda = std::ranges::all_of(devices, [](auto d) { return d.is_cuda(); });
    if (!all_cuda && hooks.amp_forced_on(options.amp))
        throw std::invalid_argument("多设备 FP16 训练需要所有 rank 均为 CUDA");
    std::vector<std::exception_ptr> errors(devices.size());
    std::vector<int> statuses(devices.size());
    std::vector<std::jthread> threads;
    try {
        for (std::size_t i = 0; i < devices.size(); ++i) threads.emplace_back([&, i] {
            try {
                auto local = options;
                local.cuda = devices[i].is_cuda();
                c10::OptionalDeviceGuard active_device;
                if (local.cuda) active_device.reset_device(devices[i]);
                hooks.log_rank(i, devices.size(), devices[i]);
                if (!all_cuda) hooks.disable_amp(local);
                auto rank_control = control;
                if (i) rank_control.progress = {};
                group.begin_init(i);
                statuses[i] = run(local, rank_control, TrainingRank{&group, i, devices[i]});
                if (statuses[i]) group.cancel("训练 rank " + std::to_string(i) + " 退出");
            } catch (const std::exception& e) {
                errors[i] = std::current_exception();
                group.cancel(e.what());
            } catch (...) {
                errors[i] = std::current_exception();
                group.cancel("训练 rank " + std::to_string(i) + " 失败");
            }
        });
    } catch (...) { group.cancel("无法启动训练 rank"); throw; }
    for (auto& thread : threads) thread.join();
    if (control.stop.stop_requested()) return hooks.cancelled_status();
    for (auto& e : errors) if (e) std::rethrow_exception(e);
    for (auto status : statuses) if (status) return status;
    return 0;
}
}  // namespace gsv::train
