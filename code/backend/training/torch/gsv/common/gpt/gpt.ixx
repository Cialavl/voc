export module gsv.training.gpt;
import std;
import gsv.training.control;
import gsv.training.job;
import gsv.training.publication;

export extern "C++" {

// ============================================================================
// gsv_cpp —— src/train/s1_adam_poc.hpp
//
// M4-b POC：ScaledAdam + WarmupCosineLRSchedule 的 C++ 移植对拍入口。
//   --train-poc-s1-adam [--models <dir>]
// 目录下需要：
//   s1_train_fwd.pt      （tools/py/export_s1_train.py 产物，可微训练前向）
//   train_probe.pt       （同上：batch 输入）
//   scaledadam_ref.pt    （tools/py/scaledadam_ref.py 产物：官方 ScaledAdam 参考）
// ============================================================================

namespace gsv::train {

struct S1AdamPocOptions {
    // --models 指定的目录（默认 <工程根>/out/models/train）
    std::filesystem::path models_dir;
};

// 返回 0：全部校验通过；1：有校验项失败（详细结果已打印）；异常由 main 统一兜底
int run_s1_adam_poc(const S1AdamPocOptions& options);

}  // namespace gsv::train

// ============================================================================
// gsv_cpp —— src/train/s1_finetune.hpp
//
// S1（GPT/AR）微调：在 s1_train_fwd.pt（可微 TorchScript 训练前向）上做 C++ 训练循环。
//   --train-s1 --features <dir> [--models <train 目录>] [--out <目录>] [--epochs N] [--batch B]
//              [--lr 0.01] [--device cpu|cuda] [--seed N] [--max-steps N]
//
// 与官方（GPT-SoVITS/AR/models/t2s_lightning_module.py:42-57,120-146 与
// AR/modules/{optim.py,lr_schedulers.py}）对齐的训练循环口径：
//   1) 优化器 ScaledAdam：lr=0.01、betas=(0.9,0.95)、clipping_scale=2.0、
//      clipping_update_period=1000、scalar_lr_scale=0.1（其余用官方默认值）；
//   2) 学习率：官方仓库 lr_schedulers.py:58 的本地改动把 lr 永久锁成 0.002
//      （"self.lr = lr = self.end_lr = 0.002"）——默认复刻该 quirk（S1LrScheduleMode::kOfficialQuirk）；
//      同时提供被覆盖之前的 warmup+cosine 公式档（S1LrScheduleMode::kFormula）；
//   3) 梯度累积：每 4 个 batch 一次 optimizer.step()；官方判定条件是
//      "batch_idx > 0 and batch_idx % 4 == 0"（epoch 内 0 基 batch 下标），因此每个 epoch
//      的第一次更新发生在第 5 个 batch 之后、之后每 4 个 batch 一次；
//   4) 训练前 module.train()（dropout 生效），验证 / 导出前 module.eval()，切换有日志与数值验证；
//   5) checkpoint：
//        s1_ckpt_e<N>.pt    全量 ckpt（model + ScaledAdam 状态 + epoch/global_step/调度步数/RNG，
//                           纯 Python pickle 格式，torch.load 可读；用于续训，默认自动读 out_dir 最新一份）
//        s1_half_e<N>.ckpt  推理半精度 ckpt {weight, config, info}（官方 s1_train.py:62-81 的格式，
//                           config 取自基础 ckpt s1v3.ckpt，info 为 "GPT-e<N>"）
//        s1_finetuned.pt    训练后的 TorchScript 模块（参数已更新；tools/py/export_s1_finetuned.py 用）
//        s1_e<N>.pt / s1_best.pt（沿用旧行为；--no-snapshots 关闭每 epoch 快照）
//        train_report.txt   逐 batch loss/acc + 每次优化器更新 + 各 epoch 验证指标
// ============================================================================

namespace gsv::train {

// 学习率口径：
//   kOfficialQuirk —— 复刻仓库当前实际行为：第一次 optimizer.step() 用构造时的 lr（官方 0.01），
//                     scheduler.step() 之后 lr 恒为 lr_quirk（0.002）；
//   kFormula       —— 复刻被本地改动覆盖之前的 warmup+cosine 公式（configs/s1longer-v2.yaml）。
enum class S1LrScheduleMode {
    kOfficialQuirk,
    kFormula,
};

struct S1YamlConfig {
    bool from_yaml = false;
    std::optional<int> heads, pad_value, max_eval_samples, inference_top_k, linear_units, random_bert;
    std::optional<int> vocab, phone_vocab, embedding_dim, hidden_dim, layers, eos;
    std::optional<double> embedding_dropout, gradient_clip;
};

struct S1FinetuneOptions {
    // ---- 数据 / 输出（与旧版一致，main.cpp 现有接线不用改）----
    std::filesystem::path features_dir;  // features.pt + index.tsv
    std::filesystem::path train_models;  // s1_train_fwd.pt 所在目录
    std::filesystem::path out_dir;
    std::filesystem::path save_weight_dir;
    std::filesystem::path pretrained;
    std::filesystem::path phoneme_path, semantic_path;
    std::optional<int> max_sec;
    S1YamlConfig yaml;
    std::string experiment_name = "s1";
    std::string version = "v5turbo";
    int epochs = 3;
    int batch = 2;
    double lr = 0.01;  // ScaledAdam 初始 lr（官方 configure_optimizers lr=0.01；--lr 覆盖）
    bool cuda = false;
    std::string devices;
    bool dpo = false;
    int seed = 20261122;
    int log_every = 5;
    int max_steps = 0;  // 0 = 全部；按「batch 数」计（不是 optimizer step 数）
    int freeze_layers = 0;        // >0：冻结前 N 层 Transformer（0 = 全参数训练）
    int early_stop_patience = 0;  // >0：val 连续 K 个 epoch 不改善就停
    bool save_snapshots = false;  // 是否每个 epoch 都存 311 MB 的 TorchScript 快照

    // ---- ScaledAdam（官方 t2s_lightning_module.py:120-146）----
    double beta1 = 0.9;
    double beta2 = 0.95;
    std::optional<double> clipping_scale = 2.0;
    double scalar_lr_scale = 0.1;
    double eps = 1.0e-08;
    double param_min_rms = 1.0e-05;
    double param_max_rms = 3.0;
    double scalar_max = 10.0;
    std::int64_t size_update_period = 4;
    std::int64_t clipping_update_period = 1000;

    // ---- 学习率调度 ----
    S1LrScheduleMode lr_mode = S1LrScheduleMode::kOfficialQuirk;
    double lr_quirk = 0.002;        // 官方锁定值（lr_schedulers.py:58）
    double lr_init = 1.0e-05;       // 公式档：configs/s1longer-v2.yaml optimizer.lr_init
    double lr_end = 1.0e-04;        // 公式档：optimizer.lr_end
    std::int64_t warmup_steps = 2000;  // 公式档：optimizer.warmup_steps
    std::int64_t decay_steps = 40000;  // 公式档：optimizer.decay_steps

    // ---- 梯度累积（官方 t2s_lightning_module.py:53-57）----
    int accumulation_steps = 4;

    // ---- checkpoint / 续训 ----
    bool resume = true;                  // 自动读 out_dir 下最新的 s1_ckpt_e*.pt
    std::filesystem::path resume_from;   // 非空则显式指定 ckpt（优先于自动探测）
    bool save_full_ckpt = true;
    bool keep_latest_ckpt = false;
    int full_ckpt_every_epochs = 1;
    bool save_half_ckpt = true;          // 推理半精度 ckpt {weight, config, info}
    std::filesystem::path config_json;   // 架构信息（train_models/config.json）；空 = 自动探测

    // ---- 模式切换验证 ----
    bool verify_train_mode = true;  // 训练前做一次 train()/eval() 数值对比并写日志

    // ---- 精度 / 数据加载（官方口径）----
    // AMP：官方 s1_train.py:123 Trainer(precision="16-mixed")（CUDA）；CPU 自动回退 fp32
    AmpMode amp = AmpMode::Auto;
    // 数据加载并行：官方 AR/data/data_module.py:57-60 num_workers=4（prefetch_factor=2）
    int data_workers = 4;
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

ScaledAdamOptions scaled_adam_options(const S1FinetuneOptions& options);
std::optional<WarmupCosineSchedule> make_lr_schedule(const S1FinetuneOptions& options);
double next_learning_rate(const S1FinetuneOptions& options, std::optional<WarmupCosineSchedule>& schedule);

// ============================================================================
// R07：S1 有效参数更新预检/统计（纯规则，仅依赖 std；训练与离线策略测试共用）
//
// 官方累积节奏（t2s_lightning_module.py:54）：每个 epoch 内以 0 基 batch 下标判定，
// batch_idx > 0 且 batch_idx % accumulation_steps == 0 时才执行一次 optimizer.step()；
// 每轮下标从 0 重新开始，跨轮只保留待累积梯度。因此“每轮 1..accumulation 个 batch”
// 或 max_steps 太小时一次优化器更新都不会发生，不能按“训练完成并发布可交付权重”返回。
// ============================================================================
struct S1UpdatePlan {
    std::int64_t epochs_remaining = 0;    ///< 本次还要跑的 epoch 数（epochs - start_epoch）
    std::int64_t batches_per_epoch = 0;   ///< 每轮实际 batch 数
    std::int64_t accumulation_steps = 4;  ///< <=0 时按 1 处理（每 batch 都更新）
    std::int64_t max_steps = 0;           ///< 0 = 不限；总计口径（含 batches_before）
    std::int64_t batches_before = 0;      ///< 本次之前已处理的 batch 数（续训为 global_step）
};

struct S1UpdateOutcome {
    std::int64_t batches_processed = 0;   ///< 本次实际处理的 batch 数
    std::int64_t planned_updates = 0;     ///< 按累积节奏应执行的 optimizer.step() 次数
    std::int64_t effective_updates = 0;   ///< 实际生效的更新次数（扣除 AMP 非有限梯度跳过）
    std::int64_t skipped_updates = 0;     ///< 本次被 AMP GradScaler 跳过的更新次数
    std::int64_t pending_gradients = 0;   ///< 结束时已累积但尚未 step 的 batch 数
    [[nodiscard]] bool has_effective_update() const noexcept { return effective_updates > 0; }
};

/// 预检/模拟：按 S1 累积节奏与步数上限估算本次的更新统计（skipped=0，effective=planned）。
S1UpdateOutcome plan_s1_updates(const S1UpdatePlan& plan);

/// 运行时汇总：由实际计数得到本次统计（planned = effective + skipped；负数钳为 0）。
S1UpdateOutcome summarize_s1_updates(std::int64_t batches_processed, std::int64_t effective_updates,
                                     std::int64_t skipped_updates, std::int64_t pending_gradients) noexcept;

/// 叠加 AMP 跳过次数：effective = planned - skipped；skipped 越界（<0 或 >planned）返回 nullopt。
std::optional<S1UpdateOutcome> account_s1_update_skips(S1UpdateOutcome planned, std::int64_t skipped_updates);

/// R07：只有本次至少发生一次有效参数更新，才允许把训练结果当“可交付推理权重/最终模型”发布。
bool s1_deliverable_weights_allowed(const S1UpdateOutcome& outcome) noexcept;

/// R07：S1 训练入口在“本次零有效更新”时的返回码（非 0、非 kTrainingCancelled；外层按失败处理，
/// 详细原因在日志与 train_report.txt 的 effective_updates= 行）。
inline constexpr int kTrainingNoEffectiveUpdate = 4;

// hooks 为空时后端保持旧的直接副作用实现（发布共享权重/清理旧断点/切换别名），
// 既有两参调用兼容；业务入口（run_training_job）注入 PublicationHooks 接管副作用。
int run_s1_finetune(const S1FinetuneOptions& options, const TrainingControl& control = {},
                    const PublicationHooks& hooks = {});
int run_experiment_finetune(S1FinetuneOptions options, const std::filesystem::path& experiment,
                           const std::filesystem::path& frontend);

}  // namespace gsv::train

// ============================================================================
// gsv_cpp —— src/train/s1_poc.hpp
//
// M4-a POC：S1（GPT/AR）训练前向的 C++ autograd 验证入口。
//   --train-poc [--models <dir>]
// 目录下需要 tools/py/export_s1_train.py 的三个产物：
//   s1_train_fwd.pt / train_probe.pt / config.json
// ============================================================================

namespace gsv::train {

struct S1PocOptions {
    // --models 指定的目录（默认 <工程根>/out/models/train）
    std::filesystem::path models_dir;
};

// 返回 0：全部校验通过；1：有校验项失败（详细结果已打印）；异常由 main 统一兜底
int run_s1_poc(const S1PocOptions& options);

}  // namespace gsv::train

}
