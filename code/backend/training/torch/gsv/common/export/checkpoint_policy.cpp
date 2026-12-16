module gsv.training.publication;
import std;
import gsv.training.job;
import voc.compute.training;

// 纯检查点/发布策略实现：只依赖 std 与计算/任务契约（不 import Torch、不访问文件系统）。
// 规则逐条对应 s1_finetune.cpp / s2_finetune.cpp run_rank 现有门控与命名；
// 任何变化都必须先改这里的纯函数与 training.policy 真值表，再由后端执行计划。

extern "C++" {
namespace gsv::train {
namespace {
namespace fs = std::filesystem;

// UTF-8 字符串 -> path：Windows 上 fs::path(std::string) 按 ANSI 代码页解释，
// 这里经 std::u8string 中转（与 gsv::utf8::to_path 对合法 UTF-8 一致），保证中文实验名可用。
fs::path path_from_utf8(std::string_view utf8) {
    std::u8string text(utf8.size(), u8'\0');
    for (std::size_t i = 0; i < utf8.size(); ++i) {
        text[i] = static_cast<char8_t>(static_cast<unsigned char>(utf8[i]));
    }
    return fs::path(text);
}

} // namespace

ResumePlan plan_resume(TrainingKind kind, const fs::path& out_dir, const fs::path& resume_from,
                       bool resume_enabled) {
    ResumePlan plan;
    // 既有门控：options.resume || !options.resume_from.empty()
    if (!(resume_enabled || !resume_from.empty())) {
        return plan;
    }
    const bool s1 = kind == TrainingKind::S1;
    const bool lora = kind == TrainingKind::S2Lora;
    const std::string_view prefix = s1 ? std::string_view{} : s2_checkpoint_prefix(lora);
    const auto found = resume_checkpoint(out_dir, resume_from, prefix);
    if (!found.has_value()) {
        plan.state = ResumePlan::State::NotFound;
        return plan;
    }
    plan.state = ResumePlan::State::Load;
    plan.path = *found;
    if (s1) {
        // 既有口径：S1 仅按扩展名 .ckpt 选择 Lightning 读取器，其余走 native pickle。
        plan.format = plan.path.extension() == ".ckpt" ? ResumeFormat::LightningS1 : ResumeFormat::NativeS1;
    } else {
        plan.format = ResumeFormat::NativeS2;
    }
    return plan;
}

std::string_view s2_checkpoint_prefix(bool lora_enabled) {
    return lora_enabled ? "LORA_G_" : "G_";
}

fs::path lightning_s1_checkpoint_path(const fs::path& out_dir, std::int64_t epoch_done,
                                      std::int64_t scheduler_steps) {
    return out_dir / "ckpt" / ("epoch=" + std::to_string(epoch_done - 1) + "-step=" +
                               std::to_string(scheduler_steps) + ".ckpt");
}

bool s1_lightning_enabled(bool save_full_ckpt, int freeze_layers) {
    return save_full_ckpt && freeze_layers == 0;
}

S1EpochPlan plan_s1_epoch(const S1PublicationPolicy& policy, const S1EpochFacts& facts) {
    S1EpochPlan plan;
    // 与 run_rank 相同：publish_epoch 只依赖 leader 与保存节奏，与 save_full_ckpt 解耦。
    const bool publish_epoch = facts.leader && voc::compute::save_epoch(facts.epoch_done, policy.full_ckpt_every_epochs);
    if (facts.leader && policy.save_snapshots) {
        plan.snapshot = policy.out_dir / ("s1_e" + std::to_string(facts.epoch_done) + ".pt");
    }
    if (facts.leader && facts.has_validation && facts.validation_improved) {
        plan.best = policy.out_dir / "s1_best.pt";
    }
    if (publish_epoch && policy.save_full_ckpt) {
        plan.full_checkpoint = policy.out_dir / ("s1_ckpt_e" + std::to_string(facts.epoch_done) + ".pt");
        if (s1_lightning_enabled(policy.save_full_ckpt, policy.freeze_layers)) {
            plan.lightning_target = lightning_s1_checkpoint_path(policy.out_dir, facts.epoch_done, facts.scheduler_steps);
        }
        plan.prune_native_after = policy.keep_latest_ckpt;
    }
    if (plan.lightning_target && policy.keep_latest_ckpt) {
        plan.prune_lightning_after = true;
    }
    if (publish_epoch && policy.save_half_ckpt) {
        plan.half_checkpoint = policy.out_dir / ("s1_half_e" + std::to_string(facts.epoch_done) + ".ckpt");
        plan.shared_weights = SharedWeightPlan{
            *plan.half_checkpoint,
            "GPT",
            policy.version,
            policy.experiment_name + "-e" + std::to_string(facts.epoch_done) + ".ckpt",
        };
    }
    return plan;
}

S2EpochPlan plan_s2_epoch(const S2PublicationPolicy& policy, const S2EpochFacts& facts) {
    S2EpochPlan plan;
    // 零更新只在报告里留下诊断，保留上次可恢复的断点和所有已发布产物。
    if (facts.effective_updates <= 0) return plan;
    const bool save_ckpt = facts.leader && policy.save_full_ckpt &&
                           voc::compute::save_epoch(facts.epoch_done, policy.full_ckpt_every_epochs);
    if (save_ckpt) {
        plan.full_checkpoint = s2_checkpoint_path(policy.out_dir, s2_checkpoint_prefix(policy.lora_enabled),
                                                  facts.global_step, policy.keep_latest_ckpt);
        plan.prune_native_after = policy.keep_latest_ckpt;
    }
    if (facts.leader && !policy.lora_enabled && facts.has_validation && facts.validation_improved) {
        plan.best = policy.out_dir / "s2_best.pt";
    }
    if (facts.leader && policy.lora_enabled && facts.batches_ran && policy.save_inference_weights &&
        (save_ckpt || !policy.lora_weights_at_checkpoint)) {
        const std::string local_filename = std::format("{}_e{}_s{}_l{}.pth", policy.experiment_name,
                                                       facts.epoch_done, facts.global_step, policy.lora_rank);
        const fs::path local_path = policy.out_dir / path_from_utf8(local_filename);
        S2InferencePlan inference;
        inference.format = S2InferencePlan::Format::SovitsLora;
        inference.local_path = local_path;
        inference.local_filename = local_filename;
        inference.shared = SharedWeightPlan{local_path, "SoVITS", policy.lora_version, local_filename};
        plan.inference = std::move(inference);
    } else if (!policy.lora_enabled && save_ckpt && facts.batches_ran && facts.base_config_available &&
               policy.save_inference_weights) {
        const std::string local_filename = std::format("s2_full_e{}_s{}.pth", facts.epoch_done, facts.global_step);
        const std::string shared_filename = std::format("{}_e{}_s{}.pth", policy.experiment_name,
                                                        facts.epoch_done, facts.global_step);
        const fs::path local_path = policy.out_dir / path_from_utf8(local_filename);
        const std::string version = policy.lora_version.empty() ? std::string("v5turbo") : policy.lora_version;
        S2InferencePlan inference;
        inference.format = S2InferencePlan::Format::SovitsFull;
        inference.local_path = local_path;
        inference.local_filename = local_filename;
        inference.shared = SharedWeightPlan{local_path, "SoVITS", version, shared_filename};
        plan.inference = std::move(inference);
    }
    return plan;
}

FinalArtifactPlan plan_final_artifacts(TrainingKind kind, const fs::path& out_dir, bool leader, bool cancelled, std::int64_t effective_updates) {
    FinalArtifactPlan plan;
    if (cancelled || !leader || effective_updates <= 0) {
        return plan;
    }
    switch (kind) {
    case TrainingKind::S1:
        plan.finetuned = out_dir / "s1_finetuned.pt";
        break;
    case TrainingKind::S2Full:
        plan.finetuned = out_dir / "s2_finetuned.pt";
        break;
    case TrainingKind::S2Lora:
        break;
    }
    return plan;
}

BestTracker::BestTracker(double initial_best) : best_(initial_best) {}

bool BestTracker::observe(bool has_validation, double validation_loss) {
    if (has_validation && validation_loss < best_) {
        best_ = validation_loss;
        epochs_without_improvement_ = 0;
        return true;
    }
    ++epochs_without_improvement_;
    return false;
}

bool BestTracker::should_early_stop(int patience, bool has_validation) const noexcept {
    return patience > 0 && has_validation && epochs_without_improvement_ >= patience;
}

} // namespace gsv::train
} // extern "C++"
