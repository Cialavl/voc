module;
#include <torch/types.h>

export module gsv.training.gpt.optimizer;
import std;
import gsv.training.gpt;

export extern "C++" {

namespace torch::jit { struct Module; }

namespace gsv::train {

// Reuse the V5 training operators and create newly initialized parameters for a YAML architecture.
void initialize_s1_architecture(torch::jit::Module& training, const S1YamlConfig& config);

} // namespace gsv::train

// ============================================================================
// gsv_cpp —— src/train/scaled_adam.hpp
//
// M4-b POC：GPT-SoVITS S1 训练用的优化器 / 学习率调度的 C++ 移植。
//
//   * ScaledAdam         <- GPT_SoVITS/AR/modules/optim.py::ScaledAdam（逐字移植）
//   * WarmupCosineSchedule <- GPT_SoVITS/AR/modules/lr_schedulers.py::WarmupCosineLRSchedule
//
// 为什么是「逐字移植」而不是简化
// ------------------------------
// 官方 ScaledAdam 是一套很特殊的优化器，任何一处细节都会让 3 步后的权重对不上：
//   * 每个参数的学习率按该参数的 RMS 缩放：alpha = -lr * (1-beta1) * clamp(param_rms, min=param_min_rms)；
//   * 每 size_update_period 步做一次「参数尺度」更新（_size_update，delta 再叠一层）；
//   * 全局裁剪：把每个参数的梯度先乘 param_rms 再算全局范数，与最近 clipping_update_period 步
//     的中位数 * clipping_scale 比较，得到 <=1 的裁剪系数；
//   * numel==1 的标量参数走 _step_scalar（普通 Adam + scalar_max 截断，lr 再乘 scalar_lr_scale）；
//   * 第 1 步不会裁剪（state 未初始化），第 step 步实际使用的系数在 state 初始化之后才计算。
//
// 官方实现为了 GPU 性能把同形状参数 stack 成 batched 张量再更新；数学上每个参数是独立的
// （唯一的跨参数耦合是全局裁剪系数），所以这里逐参数实现，结果完全相同。
//
// 参数名 / 顺序
// -------------
// 官方 configure_optimizers() 传 parameters_names=[model.named_parameters() 的名字]，
// 参数顺序即 named_parameters() 顺序。本类按调用方给的顺序处理，不依赖顺序（数学独立），
// 但 --train-poc-s1-adam 会先和 Python 参考的名单逐项核对，防止对拍时错位。
//
// WarmupCosine 的仓库 quirk
// -------------------------
// 仓库 lr_schedulers.py 的 step() 末尾有本地改动：
//     self.lr = lr = self.end_lr = 0.002  ###锁定用线性###不听话，直接锁定！
//     self.set_lr(lr)  # 而 set_lr 又把 param_group["lr"] 设成 self.end_lr（=0.002）
// 于是仓库类实际输出恒为 0.002。本实现移植的是「被覆盖之前」的 warmup+cosine 公式
// （正式训练应该用这个），--train-poc-s1-adam 会同时打印仓库实际值并如实标注差异。
// ============================================================================

namespace gsv::train {

// 优化器要更新的一个参数（名字只用于日志 / 对拍；tensor 是 TorchScript 模块里的真参数）
struct TrainableParameter {
    std::string name;
    torch::Tensor tensor;
};

// ScaledAdam 超参：默认值与 AR/modules/optim.py::ScaledAdam.__init__ 完全一致
struct ScaledAdamOptions {
    double lr = 3e-2;
    double beta1 = 0.9;
    double beta2 = 0.98;
    std::optional<double> clipping_scale = std::nullopt;  // GT-SoVITS 用 2.0
    double scalar_lr_scale = 0.1;
    double eps = 1.0e-08;
    double param_min_rms = 1.0e-05;
    double param_max_rms = 3.0;
    double scalar_max = 10.0;
    std::int64_t size_update_period = 4;
    std::int64_t clipping_update_period = 100;
};

// 优化器状态的「可序列化视图」（本轮新增，供 s1_finetune 的续训 ckpt 使用）。
// 张量字段是原状态张量的句柄（不复制数据），调用方只读；未初始化的参数其张量字段为
// undefined（写 ckpt 时记 None）。
struct ScaledAdamParameterState {
    std::int64_t step = 0;
    bool initialized = false;
    torch::Tensor delta;            // 参数变化量的动量
    torch::Tensor exp_avg_sq;       // 梯度二阶矩（主更新用）
    torch::Tensor param_rms;        // 0 维：参数 RMS（numel > 1 时才定义）
    torch::Tensor scale_exp_avg_sq; // 0 维：尺度更新的二阶矩
    torch::Tensor scale_grads;      // [size_update_period]：尺度更新的梯度缓冲
};

struct ScaledAdamState {
    std::vector<ScaledAdamParameterState> parameters;  // 顺序与构造时一致
    std::int64_t group_step = 0;
    double last_clipping_scale = 1.0;
    torch::Tensor model_norms;               // [clipping_update_period]；undefined = 尚未建立
    std::optional<double> model_norm_threshold;
    std::int64_t num_clipped = 0;
};

// 逐参数 ScaledAdam。用法：optimizer.zero_grad(); forward/backward; optimizer.step();
class ScaledAdam {
public:
    ScaledAdam(std::vector<TrainableParameter> parameters, ScaledAdamOptions options);

    ScaledAdam(const ScaledAdam&) = delete;
    ScaledAdam& operator=(const ScaledAdam&) = delete;

    // 与 torch.optim.Optimizer.zero_grad() 等价（这里保留梯度张量并清零，数学上与 set_to_none 相同）
    void zero_grad();

    // 执行一次完整 step（内部整体在 no_grad 下做就地更新）
    void step();

    // 运行期切换学习率（对应官方 param_group["lr"] 每步读取；仓库 WarmupCosineLRSchedule
    // 的 step() 会在 optimizer.step() 之后把 lr 改成别的值，见 lr_schedulers.py:58）
    void set_lr(double lr);

    // 优化器状态的导出 / 导入（续训 ckpt 用；不改动现有 step 行为）
    [[nodiscard]] ScaledAdamState state() const;
    void load_state(const ScaledAdamState& state);

    [[nodiscard]] std::int64_t step_count() const { return group_step_; }
    [[nodiscard]] double last_clipping_scale() const { return last_clipping_scale_; }
    [[nodiscard]] const ScaledAdamOptions& options() const { return options_; }
    [[nodiscard]] const std::vector<TrainableParameter>& parameters() const { return parameters_; }
    [[nodiscard]] std::size_t parameter_count() const { return parameters_.size(); }

private:
    struct ParameterState {
        std::int64_t step = 0;
        bool initialized = false;
        torch::Tensor delta;            // 参数变化量的动量
        torch::Tensor exp_avg_sq;       // 梯度二阶矩（主更新用）
        torch::Tensor param_rms;        // 0 维：参数 RMS（numel > 1 时才定义）
        torch::Tensor scale_exp_avg_sq; // 0 维：尺度更新的二阶矩
        torch::Tensor scale_grads;      // [size_update_period]：尺度更新的梯度缓冲
    };

    // 取梯度；没有梯度时返回 zeros_like（等价官方 torch.stack([zeros_like(p) if p.grad is None ...])）
    static torch::Tensor gradient_or_zeros(const torch::Tensor& tensor);

    void init_state(const torch::Tensor& tensor, ParameterState& state) const;
    // 全局裁剪系数（<=1）；第 1 步 / 未到 clipping_update_period 时返回 1.0
    double compute_clipping_scale();
    // 对应官方 _size_update / _step / _step_scalar；apply_one 对应 _step_one_batch
    void apply_size_update(const torch::Tensor& tensor, ParameterState& state) const;
    void apply_step(const torch::Tensor& tensor, ParameterState& state) const;
    void apply_scalar_step(const torch::Tensor& tensor, ParameterState& state) const;
    void apply_one(const torch::Tensor& tensor, ParameterState& state, double clipping_scale) const;

    std::vector<TrainableParameter> parameters_;
    std::vector<ParameterState> states_;
    ScaledAdamOptions options_;

    std::int64_t group_step_ = 0;
    double last_clipping_scale_ = 1.0;
    torch::Tensor model_norms_;                 // [clipping_update_period]
    std::optional<double> model_norm_threshold_;
    std::int64_t num_clipped_ = 0;
};

// ============================================================================
// WarmupCosineLRSchedule（公式版；仓库 step() 里覆盖成 0.002 的那行不移植）
//   step < warmup      : init + (peak-init)/warmup * step
//   step > total       : end
//   其余               : end + 0.5*(1+cos(pi*(step-warmup)/(total-warmup)))*(peak-end)
// 语义与仓库一致：lr_at(step) 里的 step 是「调用 step() 之前的 _current_step」。
// ============================================================================
struct WarmupCosineOptions {
    double init_lr = 1e-5;
    double peak_lr = 0.01;
    double end_lr = 1e-4;
    std::int64_t warmup_steps = 2000;
    std::int64_t total_steps = 40000;
};

class WarmupCosineSchedule {
public:
    explicit WarmupCosineSchedule(WarmupCosineOptions options) : options_(options) {}

    [[nodiscard]] double lr_at(std::int64_t step) const;
    // 与仓库 step() 同序：返回当前档 lr，然后 current_step += 1
    double step();
    [[nodiscard]] std::int64_t current_step() const { return current_step_; }
    [[nodiscard]] const WarmupCosineOptions& options() const { return options_; }

private:
    WarmupCosineOptions options_;
    std::int64_t current_step_ = 0;
};

}  // namespace gsv::train

namespace gsv::train {
struct LightningS1Checkpoint {
    std::int64_t epochs = 0, batches = 0, updates = 0, scheduler_steps = 0;
    double lr = 0.;
    double grad_scale = 1.;
    bool scaled = false;
    std::int64_t growth_tracker = 0;
    std::unordered_map<std::string, torch::Tensor> model;
    ScaledAdamState optimizer;
};
LightningS1Checkpoint read_lightning_s1(const std::filesystem::path& path,
    const torch::jit::Module& graph, const std::vector<TrainableParameter>& trainables);

}

}
