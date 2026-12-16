export module gsv.training.publication;
import std;
import gsv.training.job;

export extern "C++" {

namespace gsv::train {

// S1 uses epoch and Lightning checkpoints. S2 selects G_ or LORA_G_ by step.
std::optional<std::filesystem::path> resume_checkpoint(const std::filesystem::path& out_dir,
    const std::filesystem::path& requested, std::string_view prefix = {});
std::filesystem::path s2_checkpoint_path(const std::filesystem::path& out_dir, std::string_view prefix,
    std::int64_t step, bool keep_latest);
void validate_experiment_name(std::string_view name);
void publish_training_file(const std::filesystem::path& path,
                           const std::function<void(std::ostream&)>& write);
void publish_checkpoint_alias(const std::filesystem::path& saved, const std::filesystem::path& alias);
std::filesystem::path publish_inference_weight(const std::filesystem::path& saved,
    const std::filesystem::path& directory, std::string_view family, std::string_view version,
    const std::string& filename);
void prune_training_checkpoints(const std::filesystem::path& keep, std::string_view prefix,
                                std::string_view suffix);

// ============================================================================
// 纯检查点/发布策略：只做规则、命名与门控，不访问文件系统、不 import Torch。
// 调用方负责按计划执行序列化、复制、清理与通知；现有 save_*/load_*/export_*
// 与格式函数保持不变。
// ============================================================================

// 恢复来源格式：S1 由解析路径扩展名决定，S2 统一为原生 G_/LORA_G_ pickle。
enum class ResumeFormat { NativeS1, LightningS1, NativeS2 };

struct ResumePlan {
    enum class State { Disabled, NotFound, Load };
    State state = State::Disabled;
    std::filesystem::path path;                    // 仅 Load 有效
    ResumeFormat format = ResumeFormat::NativeS1;  // 仅 Load 有效
};

// 与 S1/S2 run_rank 的续训门控一致：
//   !(resume_enabled || !resume_from.empty())            -> Disabled
//   resume_checkpoint(out_dir, resume_from, prefix) 为空 -> NotFound
//   否则 Load；S1 按扩展名 .ckpt 选择 LightningS1，其余 NativeS1；S2 为 NativeS2。
// kind 仅用于选择 S1 / S2 前缀（S2Lora -> "LORA_G_"，其它 S2 -> "G_"）。
ResumePlan plan_resume(TrainingKind kind, const std::filesystem::path& out_dir,
                       const std::filesystem::path& resume_from, bool resume_enabled);

// S2 检查点前缀：LoRA -> "LORA_G_"，全参 -> "G_"。
std::string_view s2_checkpoint_prefix(bool lora_enabled);

// S1 Lightning 断点目标：out_dir/ckpt/epoch=<epoch_done-1>-step=<scheduler_steps>.ckpt。
// 注意现有调用口径把 scheduler_steps 作为 attempted_updates/文件名 step。
std::filesystem::path lightning_s1_checkpoint_path(const std::filesystem::path& out_dir,
                                                   std::int64_t epoch_done,
                                                   std::int64_t scheduler_steps);

// Lightning 断点是否启用：save_full_ckpt && freeze_layers == 0。
bool s1_lightning_enabled(bool save_full_ckpt, int freeze_layers);

struct S1PublicationPolicy {
    std::filesystem::path out_dir;
    std::string experiment_name;
    std::string version = "v5turbo";
    bool save_full_ckpt = true;
    bool save_half_ckpt = true;
    bool save_snapshots = false;
    bool keep_latest_ckpt = false;
    int full_ckpt_every_epochs = 1;
    int freeze_layers = 0;
};

struct S2PublicationPolicy {
    std::filesystem::path out_dir;
    std::string experiment_name = "s2_lora";
    bool lora_enabled = false;
    int lora_rank = 0;
    std::string lora_version;
    bool save_full_ckpt = true;
    bool save_inference_weights = true;
    bool lora_weights_at_checkpoint = false;
    bool keep_latest_ckpt = false;
    int full_ckpt_every_epochs = 1;
};

// 一次 epoch 结束时已经发生的事实；策略不读取训练状态。
struct S1EpochFacts {
    std::int64_t epoch_done = 0;        // 已完成 epoch 数（1 基）
    std::int64_t global_step = 0;       // 已处理 batch 数（报告/快照命名不使用，保留给调用方记录）
    std::int64_t scheduler_steps = 0;   // Lightning 文件名/状态现有口径
    bool leader = false;                // rank.index == 0
    bool has_validation = false;
    bool validation_improved = false;
};

struct SharedWeightPlan {
    std::filesystem::path local_path;  // out_dir 下刚导出的本地权重，作为发布源
    std::string family;                // "GPT" / "SoVITS"
    std::string version;               // GPT: version；SoVITS: lora_version 或回退 v5turbo
    std::string filename;              // UTF-8 共享文件名（publish_inference_weight 的 filename）
};

struct S1EpochPlan {
    std::optional<std::filesystem::path> full_checkpoint;   // out_dir/s1_ckpt_e<N>.pt
    std::optional<std::filesystem::path> lightning_target;  // out_dir/ckpt/epoch=<N-1>-step=<S>.ckpt
    std::optional<std::filesystem::path> snapshot;          // out_dir/s1_e<N>.pt
    std::optional<std::filesystem::path> best;              // out_dir/s1_best.pt
    std::optional<std::filesystem::path> half_checkpoint;   // out_dir/s1_half_e<N>.ckpt
    std::optional<SharedWeightPlan> shared_weights;         // 与 half_checkpoint 同生共灭
    bool prune_native_after = false;     // 本次写了全量 native ckpt 且 keep_latest_ckpt
    bool prune_lightning_after = false;  // 本次写了 Lightning 且 keep_latest_ckpt
};

// 与 s1_finetune.cpp run_rank 逐条一致：
//   publish_epoch = leader && save_epoch(epoch_done, full_ckpt_every_epochs)
//   snapshot      = leader && save_snapshots
//   best          = leader && has_validation && validation_improved
//   full          = publish_epoch && save_full_ckpt
//   lightning     = full && freeze_layers == 0
//   half/shared   = publish_epoch && save_half_ckpt（与 save_full_ckpt 解耦）
S1EpochPlan plan_s1_epoch(const S1PublicationPolicy& policy, const S1EpochFacts& facts);

struct S2EpochFacts {
    std::int64_t epoch_done = 0;
    std::int64_t global_step = 0;
    bool leader = false;                 // rank.index == 0
    bool batches_ran = false;            // 本 epoch 实际处理 batch 数 > 0
    bool has_validation = false;
    bool validation_improved = false;
    std::int64_t effective_updates = 0; // 本次启动后成功执行的 optimizer.step 数量
    bool base_config_available = true;   // 当前 !weights_config.isNone()
};

struct S2InferencePlan {
    enum class Format { SovitsLora, SovitsFull };
    Format format = Format::SovitsLora;
    std::filesystem::path local_path;    // 已按 UTF-8 转换的本地导出路径
    SharedWeightPlan shared;
    std::string local_filename;          // UTF-8，用于 report 的 adapter=/weights= 行
};

struct S2EpochPlan {
    std::optional<std::filesystem::path> full_checkpoint; // G_<step>.pth / G_233333333333.pth / LORA_G_*.pth
    std::optional<std::filesystem::path> best;            // out_dir/s2_best.pt
    std::optional<S2InferencePlan> inference;
    bool prune_native_after = false;     // 本次写了 G/LORA_G ckpt 且 keep_latest_ckpt
};

S2EpochPlan plan_s2_epoch(const S2PublicationPolicy& policy, const S2EpochFacts& facts);

struct FinalArtifactPlan {
    std::optional<std::filesystem::path> finetuned;  // S1: s1_finetuned.pt；非 LoRA S2: s2_finetuned.pt
};

// 只允许主副本在有有效更新且未取消时发布最终模型。
FinalArtifactPlan plan_final_artifacts(TrainingKind kind, const std::filesystem::path& out_dir,
                                       bool leader, bool cancelled, std::int64_t effective_updates);

// best 检查点/早停的纯状态：初始 best=1e30，严格小于才算改善；无验证集的 epoch
// 按现有 S1 计数口径计为“未改善”（早停仍要求有验证集）。
class BestTracker {
public:
    explicit BestTracker(double initial_best = 1e30);

    // 返回 true 当且仅当 has_validation && validation_loss < 当前 best。
    bool observe(bool has_validation, double validation_loss);
    [[nodiscard]] bool should_early_stop(int patience, bool has_validation) const noexcept;
    [[nodiscard]] double best() const noexcept { return best_; }
    [[nodiscard]] int epochs_without_improvement() const noexcept { return epochs_without_improvement_; }

private:
    double best_;
    int epochs_without_improvement_ = 0;
};

// 清理 Lightning S1 旧断点：只删 ckpt 目录中 epoch=<digits>-step=<digits>.ckpt，
// 保留 keep（目标）与 last.ckpt 等非匹配文件；删除失败只记日志。
void prune_lightning_s1_checkpoints(const std::filesystem::path& keep);

// ============================================================================
// 切片 B：发布/保留副作用钩子（仅项目值类型；无 Torch、无文件系统实现）。
// run_s1_finetune/run_s2_finetune 接受可选 PublicationHooks；回调为空时后端走旧的
// 直接副作用实现，未注入 hooks 的既有直接调用保持兼容。
// ============================================================================

struct LightningCheckpointEvent {
    std::filesystem::path target;  // 已写出的 out_dir/ckpt/epoch=<N-1>-step=<S>.ckpt
    std::filesystem::path alias;   // 需要原子切换的 out_dir/ckpt/last.ckpt
    bool prune_old = false;        // keep_latest_ckpt：调用方决定清理旧 Lightning 断点
};

struct SavedCheckpointEvent {
    TrainingKind kind = TrainingKind::S1;
    std::filesystem::path checkpoint;  // 已写出的全量断点（native s1_ckpt_e*.pt / G_*.pth / LORA_G_*.pth）
    std::string prefix;                // 旧断点清理前缀：s1_ckpt_e / G_ / LORA_G_
    std::string suffix;                // 旧断点清理后缀：.pt / .pth
    bool prune_old = false;            // keep_latest_ckpt：调用方决定清理旧断点
};

struct InferenceWeightEvent {
    enum class Format { GptHalf, SovitsLora, SovitsFull };
    TrainingKind kind = TrainingKind::S1;
    Format format = Format::GptHalf;
    std::filesystem::path local_path;      // 已导出到 out_dir 的本地推理权重
    std::filesystem::path save_weight_dir; // 共享权重目标目录；空 = publish_inference_weight 默认工作区规则
    std::string family;                    // "GPT" / "SoVITS"
    std::string version;                   // GPT: version；SoVITS: lora_version 或回退 v5turbo
    std::string filename;                  // UTF-8 共享文件名
};

struct PublicationHooks {
    // 在 Lightning 目标文件写完后、checkpoint Published 通知前调用：
    // 业务负责 publish_checkpoint_alias(event.target, event.alias)，prune_old 时清理旧 Lightning。
    std::function<void(const LightningCheckpointEvent&)> lightning_checkpoint_saved;
    // 在全量断点保存并发出 Published(checkpoint) 通知后调用（S1 native / S2 G_、LORA_G_）：
    // 业务按 prune_old 决定是否清理旧 native 断点。
    std::function<void(const SavedCheckpointEvent&)> checkpoint_saved;
    // 在本地推理权重导出后调用：业务执行 publish_inference_weight 并返回实际共享目标路径，
    // 后端据此写 report 的 shared_weights= 行并保持既有通知顺序。
    std::function<std::filesystem::path(const InferenceWeightEvent&)> publish_weights;
};

} // namespace gsv::train

}
