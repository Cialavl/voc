#pragma once
// Backend-private S1 optimizer / Lightning checkpoint helpers.
// Kept as a plain header (not a module interface): torch::Tensor / torch::jit
// types stay inside the Torch training backend implementation. The business
// option structs (S1YamlConfig / ScaledAdamOptions) are deliberately not named
// here; the backend uses the plain mirrors below so this header can be included
// from the global module fragment of the Torch training TUs.
#include <torch/types.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace torch::jit { struct Module; }

namespace gsv::train {

// Subset of the S1 YAML architecture overrides consumed by initialize_s1_architecture.
struct S1ArchitectureConfig {
    std::optional<int> heads, vocab, phone_vocab, embedding_dim, hidden_dim, layers, eos;
};

// Reuse the V5 training operators and create newly initialized parameters for a YAML architecture.
void initialize_s1_architecture(torch::jit::Module& training, const S1ArchitectureConfig& config);

// ============================================================================
// ScaledAdam / WarmupCosineSchedule（S1 训练优化器；后端私有超参副本）
//
// 超参默认值与 gsv.training.gpt::ScaledAdamOptions 一致；由 s1_finetune 在调用
// 构造前从业务 ScaledAdamOptions 逐字段转换。
// ============================================================================

// ScaledAdam 超参：默认值与 AR/modules/optim.py::ScaledAdam.__init__ 完全一致
struct ScaledAdamConfig {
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

// 优化器要更新的一个参数（名字只用于日志 / 对拍；tensor 是 TorchScript 模块里的真参数）
struct TrainableParameter {
    std::string name;
    torch::Tensor tensor;
};

// 优化器状态的「可序列化视图」（供 s1_finetune 的续训 ckpt 使用）。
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
    ScaledAdam(std::vector<TrainableParameter> parameters, ScaledAdamConfig options);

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
    [[nodiscard]] const ScaledAdamConfig& options() const { return options_; }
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
    ScaledAdamConfig options_;

    std::int64_t group_step_ = 0;
    double last_clipping_scale_ = 1.0;
    torch::Tensor model_norms_;                 // [clipping_update_period]
    std::optional<double> model_norm_threshold_;
    std::int64_t num_clipped_ = 0;
};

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

}  // namespace gsv::train
