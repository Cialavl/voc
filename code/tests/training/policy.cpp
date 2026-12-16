import std;
import voc.compute.training;
import voc.compute.rvc;
import gsv.training.control;
import gsv.training.job;
import voc.compute.gsv.manifest;
import voc.data.rvc_manifest;
import gsv.training.gpt;
import gsv.training.publication;
import gsv.training.backend;
import voc.training.rvc.checkpoint_plan;

namespace {
using namespace voc::compute;

void require(bool ok, std::string_view message) {
    if (!ok) throw std::runtime_error(std::string(message));
}

void check_steps() {
    std::vector<std::size_t> updates;
    std::size_t reported = 0;
    const auto step = [&](Batch batch) {
        if (batch.update == Update::Generator) updates.push_back(batch.index);
        return Metrics{.loss = static_cast<double>(batch.index)};
    };
    const auto observe = [&](std::size_t index, const Metrics& metrics) {
        require(index == reported && metrics.loss == static_cast<double>(index), "out-of-order metrics");
        ++reported;
    };
    auto end = run_epoch({.batches = 10, .accumulation = 4}, {}, step, observe);
    require(end == EpochEnd::Completed && reported == 10, "S1 batch count");
    require(updates == std::vector<std::size_t>{4, 8}, "S1 accumulation or premature flush");

    updates.clear();
    reported = 0;
    end = run_epoch({.batches = 6, .completed = 9, .limit = 11}, {}, step, observe);
    require(end == EpochEnd::Limit && reported == 2 && updates.size() == 2, "resume limit");
    end = run_epoch({.batches = 2, .completed = 11, .limit = 11}, {}, step, observe);
    require(end == EpochEnd::Limit && updates.size() == 2, "limit before first batch");

    reported = 0;
    end = run_epoch({.batches = 2, .adversarial = true}, {}, [](Batch batch) {
        require(batch.update == Update::DiscriminatorThenGenerator, "GAN step sequence");
        return Metrics{.failed = batch.index == 1};
    }, observe);
    require(end == EpochEnd::Failed && reported == 1, "failed batch must not publish metrics");

    std::stop_source stop;
    std::size_t submitted = 0;
    const auto cancel = [&](Batch) {
        ++submitted;
        stop.request_stop();
        return Metrics{};
    };
    reported = 0;
    end = run_epoch({.batches = 4}, stop.get_token(), cancel, observe);
    require(end == EpochEnd::Cancelled && submitted == 1 && reported == 1, "stop between batches");
    end = run_epoch({.batches = 4}, stop.get_token(), cancel);
    require(end == EpochEnd::Cancelled && submitted == 1, "stop before submission");
}

void check_policy() {
    using namespace gsv::train;
    S1FinetuneOptions options;
    options.beta2 = 0.97;
    const auto adam = scaled_adam_options(options);
    require(adam.beta2 == options.beta2 && adam.lr == options.lr, "ScaledAdam options");
    auto schedule = make_lr_schedule(options);
    require(!schedule && next_learning_rate(options, schedule) == options.lr_quirk, "official S1 LR");
    options.lr_mode = S1LrScheduleMode::kFormula;
    options.warmup_steps = 2;
    options.decay_steps = 4;
    schedule = make_lr_schedule(options);
    require(schedule && schedule->step() == options.lr_init, "warmup start");
    require(std::abs(schedule->lr_at(2) - options.lr) < 1e-12, "warmup peak");
    require(std::abs(schedule->lr_at(4) - options.lr_end) < 1e-12, "cosine end");
    require(decay_factor(0.5, 0) == 1.0 && decay_factor(0.5, 2) == 0.25, "epoch decay");
    require(!save_epoch(3, 2) && save_epoch(4, 2) && save_epoch(3, 2, true), "checkpoint cadence");
    require(!resolve_train_amp(AmpMode::On, false).enabled && resolve_train_amp(AmpMode::Auto, true).enabled
            && !resolve_train_amp(AmpMode::Off, true).enabled, "AMP selection");
}

void check_sampling() {
    using namespace gsv::train;
    std::mt19937 rng(1234);
    std::vector<std::size_t> order{0, 1, 2, 3, 4};
    require(sequential_batches(order, false, 2, {0, 2}, rng) == BatchIndices{{0, 2}, {4}}, "first rank");
    require(sequential_batches(order, false, 2, {1, 2}, rng) == BatchIndices{{1, 3}, {0}}, "padded rank");
    auto expected_rng = rng;
    auto expected = order;
    std::shuffle(expected.begin(), expected.end(), expected_rng);
    auto groups = s1_batches(order, {}, 2, 1, {}, rng);
    require(groups.size() == 3 && rng == expected_rng, "S1 random state");
    std::vector<std::size_t> actual;
    for (const auto& group : groups) actual.insert(actual.end(), group.begin(), group.end());
    require(actual == expected, "S1 sample order");
}

void check_resume() {
    namespace fs = std::filesystem;
    const auto root = fs::temp_directory_path() / std::format("voc-checkpoints-{}", std::random_device{}());
    require(fs::create_directory(root), "create checkpoint fixture");
    struct Cleanup {
        fs::path path;
        ~Cleanup() { std::error_code ec; fs::remove_all(path, ec); }
    } cleanup{root};
    fs::create_directory(root / "ckpt");
    const auto touch = [&](const fs::path& path) {
        std::ofstream file(path, std::ios::binary);
        require(file.good(), "write fixture");
    };
    using namespace gsv::train;
    touch(root / "ckpt/last.ckpt");
    require(resume_checkpoint(root, {}) == root / "ckpt/last.ckpt", "Lightning fallback");
    touch(root / "ckpt/epoch=9-step=42.ckpt");
    touch(root / "s1_ckpt_e9.pt");
    require(resume_checkpoint(root, {}) == root / "ckpt/epoch=9-step=42.ckpt", "Lightning epoch offset");
    touch(root / "s1_ckpt_e10.pt");
    require(resume_checkpoint(root, {}) == root / "s1_ckpt_e10.pt", "native pending gradients");
    require(resume_checkpoint(root, root / "s1_ckpt_e9.pt") == root / "s1_ckpt_e9.pt", "explicit checkpoint");
    touch(root / "G_9.pth");
    touch(root / "G_10.pth");
    touch(root / "G_100x.pth");
    touch(root / "LORA_G_20.pth");
    require(resume_checkpoint(root, {}, "G_") == root / "G_10.pth", "S2 numeric step");
    require(resume_checkpoint(root, {}, "LORA_G_") == root / "LORA_G_20.pth", "S2 LoRA prefix");
    require(s2_checkpoint_path(root, "G_", 10, true) == root / "G_233333333333.pth", "S2 latest");
    rvc::train::StageRecord stage{.fields = {{"stage", "dataset"}, {"revision", "test-1"}}, .combined = true};
    rvc::train::write_stage_record(root, stage);
    const auto restored = rvc::train::read_stage_record(root);
    require(restored.combined && restored.fields == stage.fields, "RVC stage metadata");
    const auto latest = rvc::train::find_latest_train_checkpoint(root, "G");
    require(latest && *latest == root / "G_10.pth", "RVC numeric step");
    require(rvc::train::train_checkpoint_path(root, "D", 10, true) == root / "D_2333333.pth", "RVC latest");
}
}

void check_resume_plan() {
    namespace fs = std::filesystem;
    const auto root = fs::temp_directory_path() / std::format("voc-resume-plan-{}", std::random_device{}());
    require(fs::create_directory(root), "create resume plan fixture");
    struct Cleanup {
        fs::path path;
        ~Cleanup() { std::error_code ec; fs::remove_all(path, ec); }
    } cleanup{root};
    using namespace gsv::train;
    const auto touch = [&](const fs::path& path) {
        std::ofstream file(path, std::ios::binary);
        require(file.good(), "write resume plan fixture");
    };
    // 关闭且无显式断点：即使目录里有文件也不恢复。
    require(plan_resume(TrainingKind::S1, root, {}, false).state == ResumePlan::State::Disabled, "S1 resume disabled");
    require(plan_resume(TrainingKind::S2Full, root, {}, false).state == ResumePlan::State::Disabled, "S2 resume disabled");
    // 自动发现找不到：NotFound，不误报 Load。
    const auto missing = plan_resume(TrainingKind::S1, root, {}, true);
    require(missing.state == ResumePlan::State::NotFound && missing.path.empty(), "S1 resume not found");
    require(plan_resume(TrainingKind::S2Lora, root, {}, true).state == ResumePlan::State::NotFound, "S2 resume not found");
    // 显式断点覆盖 resume=false；既有口径不在此处检查文件存在（training.cpp 负责 require_file）。
    const auto explicit_missing = root / "missing.pt";
    const auto explicit_plan = plan_resume(TrainingKind::S1, root, explicit_missing, false);
    require(explicit_plan.state == ResumePlan::State::Load && explicit_plan.path == explicit_missing &&
            explicit_plan.format == ResumeFormat::NativeS1, "explicit resume overrides flag");
    // S1：native .pt 为 NativeS1；.ckpt 为 LightningS1。
    touch(root / "s1_ckpt_e4.pt");
    const auto native = plan_resume(TrainingKind::S1, root, {}, true);
    require(native.state == ResumePlan::State::Load && native.path == root / "s1_ckpt_e4.pt" &&
            native.format == ResumeFormat::NativeS1, "S1 native resume plan");
    fs::create_directory(root / "ckpt");
    touch(root / "ckpt" / "epoch=3-step=7.ckpt");
    touch(root / "ckpt" / "last.ckpt");
    const auto lightning = plan_resume(TrainingKind::S1, root, root / "ckpt" / "last.ckpt", false);
    require(lightning.state == ResumePlan::State::Load && lightning.path == root / "ckpt" / "last.ckpt" &&
            lightning.format == ResumeFormat::LightningS1, "S1 lightning resume plan");
    // S2：全参只发现 G_，LoRA 只发现 LORA_G_；显式路径原样返回为 NativeS2。
    touch(root / "G_12.pth");
    touch(root / "LORA_G_5.pth");
    touch(root / "G_100x.pth");
    const auto s2full = plan_resume(TrainingKind::S2Full, root, {}, true);
    require(s2full.state == ResumePlan::State::Load && s2full.path == root / "G_12.pth" &&
            s2full.format == ResumeFormat::NativeS2, "S2 full resume plan");
    const auto s2lora = plan_resume(TrainingKind::S2Lora, root, {}, true);
    require(s2lora.state == ResumePlan::State::Load && s2lora.path == root / "LORA_G_5.pth" &&
            s2lora.format == ResumeFormat::NativeS2, "S2 LoRA resume plan");
    const auto s2explicit = plan_resume(TrainingKind::S2Full, root, root / "LORA_G_5.pth", false);
    require(s2explicit.state == ResumePlan::State::Load && s2explicit.path == root / "LORA_G_5.pth" &&
            s2explicit.format == ResumeFormat::NativeS2, "S2 explicit resume plan");
}

void check_s1_publication_plan() {
    namespace fs = std::filesystem;
    using namespace gsv::train;
    const fs::path out = "out";
    S1PublicationPolicy policy;
    policy.out_dir = out;
    policy.experiment_name = "exp";
    policy.version = "v5dev";
    policy.save_full_ckpt = true;
    policy.save_half_ckpt = true;
    policy.save_snapshots = false;
    policy.keep_latest_ckpt = false;
    policy.full_ckpt_every_epochs = 1;
    policy.freeze_layers = 0;
    S1EpochFacts facts;
    facts.epoch_done = 3;
    facts.global_step = 120;
    facts.scheduler_steps = 17;
    facts.leader = true;
    facts.has_validation = true;
    facts.validation_improved = true;

    // 基本组合：full + Lightning + half/shared + best 同轮产出；Lightning step=scheduler_steps、epoch=epoch_done-1。
    {
        const auto plan = plan_s1_epoch(policy, facts);
        require(plan.full_checkpoint == out / "s1_ckpt_e3.pt", "S1 full checkpoint path");
        require(plan.lightning_target == out / "ckpt" / "epoch=2-step=17.ckpt", "S1 lightning path");
        require(plan.half_checkpoint == out / "s1_half_e3.ckpt", "S1 half checkpoint path");
        require(plan.best == out / "s1_best.pt", "S1 best path");
        require(!plan.snapshot.has_value(), "S1 snapshot disabled");
        require(!plan.prune_native_after && !plan.prune_lightning_after, "S1 no prune by default");
        require(plan.shared_weights.has_value() && plan.shared_weights->local_path == out / "s1_half_e3.ckpt" &&
                plan.shared_weights->family == "GPT" && plan.shared_weights->version == "v5dev" &&
                plan.shared_weights->filename == "exp-e3.ckpt", "S1 shared weight plan");
    }
    // snapshot / keep_latest：清理只跟随本次实际写入的产物。
    {
        auto p = policy;
        p.save_snapshots = true;
        p.keep_latest_ckpt = true;
        const auto plan = plan_s1_epoch(p, facts);
        require(plan.snapshot == out / "s1_e3.pt", "S1 snapshot path");
        require(plan.prune_native_after && plan.prune_lightning_after, "S1 prune follows published artifacts");
    }
    // save_full_ckpt=false 但 half=true：publish_epoch 仍由节奏决定，half/shared 独立产出，不清理。
    {
        auto p = policy;
        p.save_full_ckpt = false;
        p.save_half_ckpt = true;
        p.keep_latest_ckpt = true;
        const auto plan = plan_s1_epoch(p, facts);
        require(!plan.full_checkpoint.has_value() && !plan.lightning_target.has_value(), "S1 native-only disabled");
        require(plan.half_checkpoint == out / "s1_half_e3.ckpt" && plan.shared_weights.has_value(),
                "S1 half independent of save_full_ckpt");
        require(!plan.prune_native_after && !plan.prune_lightning_after, "S1 no prune when nothing full saved");
    }
    // freeze_layers>0：native-only 保留 s1_ckpt，Lightning 关闭；half 可独立开启/关闭。
    {
        auto p = policy;
        p.freeze_layers = 2;
        p.save_half_ckpt = false;
        p.keep_latest_ckpt = true;
        const auto plan = plan_s1_epoch(p, facts);
        require(plan.full_checkpoint == out / "s1_ckpt_e3.pt" && !plan.lightning_target.has_value(),
                "S1 frozen layers keep native only");
        require(!plan.half_checkpoint.has_value() && !plan.shared_weights.has_value(), "S1 half disabled");
        require(plan.prune_native_after && !plan.prune_lightning_after, "S1 native-only prune");
    }
    // 非 leader：任何产物都不发布（snapshot/best 同样只 rank0）。
    {
        auto p = policy;
        p.save_snapshots = true;
        p.keep_latest_ckpt = true;
        auto f = facts;
        f.leader = false;
        const auto plan = plan_s1_epoch(p, f);
        require(!plan.full_checkpoint && !plan.lightning_target && !plan.snapshot && !plan.best &&
                !plan.half_checkpoint && !plan.shared_weights, "S1 non-leader publishes nothing");
        require(!plan.prune_native_after && !plan.prune_lightning_after, "S1 non-leader prunes nothing");
    }
    // 保存节奏不整除：full/Lightning/half 不产出，但 snapshot/best 是每 epoch 独立门控。
    {
        auto p = policy;
        p.full_ckpt_every_epochs = 2;
        p.save_snapshots = true;
        p.keep_latest_ckpt = true;
        const auto skipped = plan_s1_epoch(p, facts);
        require(!skipped.full_checkpoint && !skipped.lightning_target && !skipped.half_checkpoint &&
                !skipped.shared_weights, "S1 cadence skips full artifacts");
        require(skipped.snapshot == out / "s1_e3.pt" && skipped.best == out / "s1_best.pt",
                "S1 snapshot/best independent of cadence");
        require(!skipped.prune_native_after && !skipped.prune_lightning_after, "S1 no prune on skipped cadence");
        auto f = facts;
        f.epoch_done = 4;
        const auto saved = plan_s1_epoch(p, f);
        require(saved.full_checkpoint == out / "s1_ckpt_e4.pt" &&
                saved.lightning_target == out / "ckpt" / "epoch=3-step=17.ckpt" &&
                saved.half_checkpoint == out / "s1_half_e4.ckpt", "S1 cadence saves at multiple");
        require(saved.prune_native_after && saved.prune_lightning_after, "S1 cadence prune");
    }
    // best/早停事实：无验证集或未改善都不产出 best。
    {
        auto f = facts;
        f.validation_improved = false;
        require(!plan_s1_epoch(policy, f).best.has_value(), "S1 best requires improvement");
        f = facts;
        f.has_validation = false;
        f.validation_improved = true;
        require(!plan_s1_epoch(policy, f).best.has_value(), "S1 best requires validation");
    }
    require(s2_checkpoint_prefix(true) == "LORA_G_" && s2_checkpoint_prefix(false) == "G_", "S2 prefixes");
    require(lightning_s1_checkpoint_path(out, 1, 0) == out / "ckpt" / "epoch=0-step=0.ckpt", "Lightning zero step");
    require(s1_lightning_enabled(true, 0) && !s1_lightning_enabled(true, 1) && !s1_lightning_enabled(false, 0),
            "S1 lightning enabled predicate");
}

void check_s2_publication_plan() {
    namespace fs = std::filesystem;
    using namespace gsv::train;
    const fs::path out = "out";
    S2PublicationPolicy policy;
    policy.out_dir = out;
    policy.experiment_name = "exp";
    policy.lora_enabled = false;
    policy.lora_rank = 0;
    policy.lora_version = "v5dev";
    policy.save_full_ckpt = true;
    policy.save_inference_weights = true;
    policy.lora_weights_at_checkpoint = false;
    policy.keep_latest_ckpt = false;
    policy.full_ckpt_every_epochs = 1;
    S2EpochFacts facts;
    facts.epoch_done = 3;
    facts.global_step = 120;
    facts.leader = true;
    facts.batches_ran = true;
    facts.effective_updates = 1;
    facts.has_validation = true;
    facts.validation_improved = true;
    facts.base_config_available = true;

    for (bool lora : {false, true}) {
        auto p = policy;
        p.lora_enabled = lora;
        auto skipped = facts;
        skipped.effective_updates = 0;
        const auto plan = plan_s2_epoch(p, skipped);
        require(!plan.inference && !plan.best && !plan.full_checkpoint && !plan.prune_native_after,
                "S2 skipped updates must preserve previous artifacts");
    }

    // S2 全参：G_<step>.pth + best + full 推理权重（本地名 vs 共享名不同）。
    {
        const auto plan = plan_s2_epoch(policy, facts);
        require(plan.full_checkpoint == out / "G_120.pth", "S2 full checkpoint path");
        require(plan.best == out / "s2_best.pt", "S2 best path");
        require(!plan.prune_native_after, "S2 no prune by default");
        require(plan.inference.has_value() && plan.inference->format == S2InferencePlan::Format::SovitsFull &&
                plan.inference->local_filename == "s2_full_e3_s120.pth" &&
                plan.inference->local_path == out / "s2_full_e3_s120.pth" &&
                plan.inference->shared.local_path == plan.inference->local_path &&
                plan.inference->shared.family == "SoVITS" && plan.inference->shared.version == "v5dev" &&
                plan.inference->shared.filename == "exp_e3_s120.pth", "S2 full inference plan");
    }
    // 全参 version 回退 + keep_latest 固定名/prune；空 lora_version 回退 v5turbo。
    {
        auto p = policy;
        p.lora_version.clear();
        p.keep_latest_ckpt = true;
        const auto plan = plan_s2_epoch(p, facts);
        require(plan.full_checkpoint == out / "G_233333333333.pth" && plan.prune_native_after, "S2 keep_latest path");
        require(plan.inference.has_value() && plan.inference->shared.version == "v5turbo", "S2 version fallback");
    }
    // 非 leader：全部不产出。
    {
        auto f = facts;
        f.leader = false;
        const auto plan = plan_s2_epoch(policy, f);
        require(!plan.full_checkpoint && !plan.best && !plan.inference && !plan.prune_native_after,
                "S2 non-leader publishes nothing");
    }
    // 保存节奏：full/inference 跟随 save_ckpt，best 独立。
    {
        auto p = policy;
        p.full_ckpt_every_epochs = 2;
        p.keep_latest_ckpt = true;
        const auto skipped = plan_s2_epoch(p, facts);
        require(!skipped.full_checkpoint && !skipped.inference && !skipped.prune_native_after,
                "S2 cadence skips full artifacts");
        require(skipped.best == out / "s2_best.pt", "S2 best independent of cadence");
        auto f = facts;
        f.epoch_done = 4;
        const auto saved = plan_s2_epoch(p, f);
        require(saved.full_checkpoint == out / "G_233333333333.pth" && saved.prune_native_after &&
                saved.inference.has_value() && saved.inference->shared.filename == "exp_e4_s120.pth",
                "S2 cadence saves at multiple");
    }
    // batches_ran / base_config_available / save_inference_weights / save_full_ckpt 对全参推理导出的门控。
    {
        auto f = facts;
        f.batches_ran = false;
        const auto no_batches = plan_s2_epoch(policy, f);
        require(no_batches.full_checkpoint && !no_batches.inference && no_batches.best,
                "S2 full inference requires batches>0");
        f = facts;
        f.base_config_available = false;
        const auto no_base = plan_s2_epoch(policy, f);
        require(no_base.full_checkpoint && !no_base.inference, "S2 full inference requires base config");
        auto p = policy;
        p.save_inference_weights = false;
        require(!plan_s2_epoch(p, facts).inference.has_value(), "S2 full inference disabled");
        p = policy;
        p.save_full_ckpt = false;
        const auto no_full = plan_s2_epoch(p, facts);
        require(!no_full.full_checkpoint && !no_full.inference && no_full.best,
                "S2 full inference requires save_full_ckpt; best independent");
        auto f2 = facts;
        f2.validation_improved = false;
        require(!plan_s2_epoch(policy, f2).best.has_value(), "S2 best requires improvement");
    }
    // S2 LoRA：LORA_G_ 前缀、无 best/无最终 TorchScript、适配器本地/共享同名。
    {
        auto p = policy;
        p.lora_enabled = true;
        p.lora_rank = 16;
        p.lora_version = "v5dev";
        p.lora_weights_at_checkpoint = false;
        const auto plan = plan_s2_epoch(p, facts);
        require(plan.full_checkpoint == out / "LORA_G_120.pth", "S2 LoRA checkpoint path");
        require(!plan.best.has_value(), "S2 LoRA no best checkpoint");
        require(plan.inference.has_value() && plan.inference->format == S2InferencePlan::Format::SovitsLora &&
                plan.inference->local_filename == "exp_e3_s120_l16.pth" &&
                plan.inference->local_path == out / "exp_e3_s120_l16.pth" &&
                plan.inference->shared.local_path == plan.inference->local_path &&
                plan.inference->shared.family == "SoVITS" && plan.inference->shared.version == "v5dev" &&
                plan.inference->shared.filename == "exp_e3_s120_l16.pth", "S2 LoRA inference plan");
    }
    // LoRA keep_latest 前缀固定名 + prune。
    {
        auto p = policy;
        p.lora_enabled = true;
        p.lora_rank = 16;
        p.lora_version = "v5dev";
        p.keep_latest_ckpt = true;
        const auto plan = plan_s2_epoch(p, facts);
        require(plan.full_checkpoint == out / "LORA_G_233333333333.pth" && plan.prune_native_after,
                "S2 LoRA keep_latest path");
    }
    // lora_weights_at_checkpoint=true：只有 save_ckpt 的 epoch 才导出适配器；节奏不命中则 both 无、best 仍按独立门控。
    {
        auto p = policy;
        p.lora_enabled = true;
        p.lora_rank = 16;
        p.lora_version = "v5dev";
        p.lora_weights_at_checkpoint = true;
        p.full_ckpt_every_epochs = 2;
        const auto skipped = plan_s2_epoch(p, facts);
        require(!skipped.full_checkpoint && !skipped.inference && !skipped.best.has_value(),
                "S2 LoRA weights-at-checkpoint skipped on non-cadence epoch");
        auto f = facts;
        f.epoch_done = 4;
        const auto saved = plan_s2_epoch(p, f);
        require(saved.full_checkpoint == out / "LORA_G_120.pth" && saved.inference.has_value() &&
                saved.inference->shared.filename == "exp_e4_s120_l16.pth", "S2 LoRA weights-at-checkpoint saved");
    }
    // lora_weights_at_checkpoint=false：每个满足 batches_ran 的 epoch 都导出适配器（即使不存 ckpt）。
    {
        auto p = policy;
        p.lora_enabled = true;
        p.lora_rank = 16;
        p.lora_version = "v5dev";
        p.lora_weights_at_checkpoint = false;
        p.full_ckpt_every_epochs = 2;
        const auto plan = plan_s2_epoch(p, facts);
        require(!plan.full_checkpoint && !plan.prune_native_after && plan.inference.has_value() &&
                plan.inference->local_filename == "exp_e3_s120_l16.pth",
                "S2 LoRA exports adapter every epoch");
    }
    // LoRA batches_ran=false / save_inference_weights=false / save_full_ckpt=false 的组合门控。
    {
        auto p = policy;
        p.lora_enabled = true;
        p.lora_rank = 16;
        p.lora_version = "v5dev";
        auto f = facts;
        f.batches_ran = false;
        const auto no_batches = plan_s2_epoch(p, f);
        require(no_batches.full_checkpoint && !no_batches.inference, "S2 LoRA inference requires batches>0");
        p.save_inference_weights = false;
        require(!plan_s2_epoch(p, facts).inference.has_value(), "S2 LoRA inference disabled");
        p = policy;
        p.lora_enabled = true;
        p.lora_rank = 16;
        p.lora_version = "v5dev";
        p.save_full_ckpt = false;
        const auto no_ckpt = plan_s2_epoch(p, facts);
        require(!no_ckpt.full_checkpoint && !no_ckpt.prune_native_after && no_ckpt.inference.has_value(),
                "S2 LoRA exports adapter without checkpoint when allowed");
        p.lora_weights_at_checkpoint = true;
        require(!plan_s2_epoch(p, facts).inference.has_value(),
                "S2 LoRA weights-at-checkpoint suppresses adapter when no checkpoint saved");
    }
    // 中文实验名：本地路径经 UTF-8 -> path 转换，文件名/共享名保持 UTF-8 字节口径。
    {
        auto p = policy;
        p.lora_enabled = true;
        p.lora_rank = 16;
        p.lora_version = "v5dev";
        const std::string name = "\xE9\x9F\xB3\xE8\x89\xB2"; // 音色
        p.experiment_name = name;
        const auto plan = plan_s2_epoch(p, facts);
        const std::string expected = name + "_e3_s120_l16.pth";
        require(plan.inference.has_value() && plan.inference->local_filename == expected &&
                plan.inference->shared.filename == expected, "S2 UTF-8 experiment name strings");
        const auto u8 = plan.inference->local_path.filename().u8string();
        require(std::string(u8.begin(), u8.end()) == expected && plan.inference->local_path.parent_path() == out,
                "S2 UTF-8 local path conversion");
    }
}

void check_final_and_best() {
    namespace fs = std::filesystem;
    using namespace gsv::train;
    const fs::path out = "out";
    require(!plan_final_artifacts(TrainingKind::S2Full, out, true, false, 0).finetuned,
            "S2 resumed at target epoch must not publish");
    require(plan_final_artifacts(TrainingKind::S1, out, true, false, 1).finetuned == out / "s1_finetuned.pt",
            "S1 final artifact");
    require(!plan_final_artifacts(TrainingKind::S1, out, true, true, 1).finetuned, "S1 cancelled no final");
    require(!plan_final_artifacts(TrainingKind::S1, out, false, false, 1).finetuned, "S1 non-leader no final");
    require(plan_final_artifacts(TrainingKind::S2Full, out, true, false, 1).finetuned == out / "s2_finetuned.pt",
            "S2 full final artifact");
    require(!plan_final_artifacts(TrainingKind::S2Full, out, true, true, 1).finetuned, "S2 cancelled no final");
    require(!plan_final_artifacts(TrainingKind::S2Full, out, false, false, 1).finetuned, "S2 non-leader no final");
    require(!plan_final_artifacts(TrainingKind::S2Lora, out, true, false, 1).finetuned, "S2 LoRA no final TorchScript");

    BestTracker tracker;
    require(tracker.best() == 1e30 && tracker.epochs_without_improvement() == 0, "BestTracker initial");
    // 无验证集：不改善，S1 计数口径仍递增。
    require(!tracker.observe(false, 0.0) && tracker.epochs_without_improvement() == 1 && tracker.best() == 1e30,
            "BestTracker no-validation epoch");
    require(tracker.observe(true, 2.0) && tracker.best() == 2.0 && tracker.epochs_without_improvement() == 0,
            "BestTracker improvement");
    require(!tracker.observe(true, 2.0) && tracker.epochs_without_improvement() == 1, "BestTracker strict less-than");
    require(tracker.observe(true, 1.5) && tracker.best() == 1.5 && tracker.epochs_without_improvement() == 0,
            "BestTracker later improvement");
    const double nan = std::numeric_limits<double>::quiet_NaN();
    require(!tracker.observe(true, nan) && tracker.epochs_without_improvement() == 1 && tracker.best() == 1.5,
            "BestTracker NaN is not an improvement");
    require(!tracker.should_early_stop(0, true), "BestTracker patience disabled");
    require(!tracker.should_early_stop(2, true), "BestTracker patience not reached");
    require(!tracker.should_early_stop(1, false), "BestTracker early stop requires validation");
    require(tracker.observe(true, 1.0) && tracker.best() == 1.0 && tracker.epochs_without_improvement() == 0,
            "improvement after NaN");
    require(!tracker.observe(true, 3.0) && !tracker.should_early_stop(2, true), "BestTracker 1 miss");
    require(!tracker.observe(true, 4.0) && tracker.should_early_stop(2, true), "BestTracker 2 misses");
    require(!tracker.should_early_stop(2, false), "BestTracker no validation never early stops");
    BestTracker edge(1e30);
    require(!edge.observe(true, 1e30) && edge.epochs_without_improvement() == 1, "BestTracker equal initial not improved");
}

void check_publication_hooks_contract() {
    using namespace gsv::train;
    PublicationHooks defaults;
    require(!defaults.lightning_checkpoint_saved && !defaults.checkpoint_saved && !defaults.publish_weights,
            "PublicationHooks default hooks are empty (legacy backend behavior)");
    int lightning_calls = 0;
    int checkpoint_calls = 0;
    PublicationHooks hooks;
    hooks.lightning_checkpoint_saved = [&](const LightningCheckpointEvent& event) {
        require(event.alias == event.target.parent_path() / "last.ckpt" && event.prune_old, "lightning event fields");
        ++lightning_calls;
    };
    hooks.checkpoint_saved = [&](const SavedCheckpointEvent& event) {
        require(event.kind == TrainingKind::S2Lora && event.prefix == "LORA_G_" && event.suffix == ".pth" &&
                event.prune_old, "checkpoint event fields");
        ++checkpoint_calls;
    };
    hooks.publish_weights = [](const InferenceWeightEvent& event) {
        require(event.format == InferenceWeightEvent::Format::SovitsLora && event.family == "SoVITS" &&
                event.version == "v5dev" && event.filename == "exp_e3_s120_l16.pth", "weight event fields");
        return event.save_weight_dir / event.filename;
    };
    hooks.lightning_checkpoint_saved(LightningCheckpointEvent{"out/ckpt/epoch=2-step=17.ckpt",
                                                                "out/ckpt/last.ckpt", true});
    hooks.checkpoint_saved(SavedCheckpointEvent{TrainingKind::S2Lora, "out/LORA_G_120.pth", "LORA_G_", ".pth", true});
    const auto shared = hooks.publish_weights(InferenceWeightEvent{
        TrainingKind::S2Lora, InferenceWeightEvent::Format::SovitsLora, "out/exp_e3_s120_l16.pth",
        "shared-dir", "SoVITS", "v5dev", "exp_e3_s120_l16.pth"});
    require(lightning_calls == 1 && checkpoint_calls == 1 && shared == std::filesystem::path("shared-dir") / "exp_e3_s120_l16.pth",
            "PublicationHooks callbacks receive project events");
}

// Slice C port: business code obtains the execution backend only from the
// injected registry; absence is a clear diagnostic and installation can be
// replaced/cleared for isolation without touching global training state.
class PolicyFakeBackend final : public gsv::train::TrainingBackend {
public:
    gsv::train::TrainingJobResult run_training_job(const gsv::train::TrainingJobOptions&,
                                                  std::stop_token,
                                                  const gsv::train::TrainingProgressFn&,
                                                  const gsv::train::PublicationHooks&) override {
        return {.cancelled = true};
    }
    int run_experiment_finetune(gsv::train::S1FinetuneOptions, const std::filesystem::path&,
                                const std::filesystem::path&, const gsv::train::PublicationHooks&) override {
        return 7;
    }
    int run_experiment_finetune(gsv::train::S2FinetuneOptions, const std::filesystem::path&,
                                const std::filesystem::path&, const gsv::train::PublicationHooks&) override {
        return 9;
    }
};

void check_training_backend_registry() {
    using namespace gsv::train;
    uninstall_training_backend();
    require(!training_backend(), "backend registry initially empty");
    bool missing_diagnostic = false;
    try {
        (void)require_training_backend();
    } catch (const std::runtime_error& error) {
        missing_diagnostic = std::string_view(error.what()).find("尚未安装") != std::string_view::npos;
    }
    require(missing_diagnostic, "missing backend reports actionable diagnostic");
    auto fake = std::make_shared<PolicyFakeBackend>();
    install_training_backend(fake);
    require(training_backend() == fake && require_training_backend() == fake, "installed backend is returned");
    auto other = std::make_shared<PolicyFakeBackend>();
    install_training_backend(other);
    require(training_backend() == other, "backend installation can be replaced");
    install_training_backend(nullptr);
    require(!training_backend(), "installing null clears the backend");
    install_training_backend(fake);
    uninstall_training_backend();
    require(!training_backend(), "uninstall clears the backend");
}

// ============================================================================
// R07：S1 有效更新预检/统计（保留官方累积节奏：首次更新在 epoch 内 batch 索引 4）
// ============================================================================
void check_s1_updates() {
    using namespace gsv::train;
    // 每轮 1..4 批（默认累积 4）：没有任何更新，不得把结果当可交付权重。
    for (std::int64_t batches : {1, 2, 3, 4}) {
        const auto outcome = plan_s1_updates(S1UpdatePlan{.epochs_remaining = 1, .batches_per_epoch = batches,
                                                          .accumulation_steps = 4});
        require(outcome.planned_updates == 0 && outcome.effective_updates == 0 &&
                    outcome.batches_processed == batches && outcome.pending_gradients == batches,
                "S1 <= accumulation batches per epoch schedule zero updates");
        require(!s1_deliverable_weights_allowed(outcome), "S1 zero updates must not be deliverable");
    }
    // 每轮 5 批：仅索引 4 更新一次。
    {
        const auto one = plan_s1_updates(S1UpdatePlan{.epochs_remaining = 1, .batches_per_epoch = 5,
                                                      .accumulation_steps = 4});
        require(one.planned_updates == 1 && one.effective_updates == 1 && one.pending_gradients == 0 &&
                    one.batches_processed == 5 && s1_deliverable_weights_allowed(one),
                "S1 five batches per epoch -> first update at index 4");
    }
    // 每轮 4 批 × 3 轮：每轮下标从 0 重新开始，跨轮保留待累积梯度但不会因此 step（有意节奏保持不变）。
    {
        const auto four = plan_s1_updates(S1UpdatePlan{.epochs_remaining = 3, .batches_per_epoch = 4,
                                                      .accumulation_steps = 4});
        require(four.planned_updates == 0 && four.batches_processed == 12 && four.pending_gradients == 12 &&
                    !s1_deliverable_weights_allowed(four),
                "S1 four batches x3 epochs keeps cadence without updates");
        const auto two = plan_s1_updates(S1UpdatePlan{.epochs_remaining = 2, .batches_per_epoch = 5,
                                                     .accumulation_steps = 4});
        require(two.planned_updates == 2 && two.batches_processed == 10 && two.pending_gradients == 0,
                "S1 five batches x2 epochs -> two updates");
    }
    // 提前限步：max_steps < 5 零更新；max_steps=5 在索引 4 更新一次。
    for (std::int64_t limit : {1, 2, 3, 4}) {
        const auto limited = plan_s1_updates(S1UpdatePlan{.epochs_remaining = 2, .batches_per_epoch = 10,
                                                          .accumulation_steps = 4, .max_steps = limit});
        require(limited.planned_updates == 0 && limited.batches_processed == limit &&
                    limited.pending_gradients == limit && !s1_deliverable_weights_allowed(limited),
                "S1 max_steps before first update must yield zero updates");
    }
    {
        const auto five = plan_s1_updates(S1UpdatePlan{.epochs_remaining = 2, .batches_per_epoch = 10,
                                                      .accumulation_steps = 4, .max_steps = 5});
        require(five.planned_updates == 1 && five.batches_processed == 5 && five.pending_gradients == 0,
                "S1 max_steps=5 reaches the first update at index 4");
    }
    // 跨轮限步：10 批/轮、上限 11 → 第 2 轮只处理索引 0（待累积），共 2 次更新、结束时待累积 2。
    {
        const auto crossed = plan_s1_updates(S1UpdatePlan{.epochs_remaining = 3, .batches_per_epoch = 10,
                                                         .accumulation_steps = 4, .max_steps = 11});
        require(crossed.batches_processed == 11 && crossed.planned_updates == 2 &&
                    crossed.pending_gradients == 2 && s1_deliverable_weights_allowed(crossed),
                "S1 batch limit crossing epochs");
    }
    // 续训：batches_before 占用总步数上限，但只统计本次新增更新数。
    {
        const auto near_limit = plan_s1_updates(S1UpdatePlan{.epochs_remaining = 1, .batches_per_epoch = 10,
                                                             .accumulation_steps = 4, .max_steps = 12,
                                                             .batches_before = 10});
        require(near_limit.batches_processed == 2 && near_limit.planned_updates == 0 &&
                    near_limit.pending_gradients == 2 && !s1_deliverable_weights_allowed(near_limit),
                "S1 resume near limit adds no new update");
        const auto more = plan_s1_updates(S1UpdatePlan{.epochs_remaining = 1, .batches_per_epoch = 10,
                                                       .accumulation_steps = 4, .batches_before = 23});
        require(more.batches_processed == 10 && more.planned_updates == 2,
                "S1 resume counts only this run's new updates");
        const auto already_done = plan_s1_updates(S1UpdatePlan{.epochs_remaining = 0, .batches_per_epoch = 10,
                                                               .accumulation_steps = 4});
        require(already_done.batches_processed == 0 && already_done.effective_updates == 0 &&
                    !s1_deliverable_weights_allowed(already_done),
                "S1 resume already at target epoch adds zero updates");
    }
    // AMP 跳过：全跳 → 零有效更新不可交付；部分跳过 → 保留跳过计数且可交付。
    {
        const auto planned = plan_s1_updates(S1UpdatePlan{.epochs_remaining = 1, .batches_per_epoch = 17,
                                                          .accumulation_steps = 4});
        require(planned.planned_updates == 4, "S1 17 batches -> updates at indices 4, 8, 12, 16");
        const auto all_skipped = account_s1_update_skips(planned, planned.planned_updates);
        require(all_skipped && all_skipped->effective_updates == 0 && all_skipped->skipped_updates == 4 &&
                    !s1_deliverable_weights_allowed(*all_skipped),
                "S1 all AMP updates skipped -> not deliverable");
        const auto partial = account_s1_update_skips(planned, 1);
        require(partial && partial->effective_updates == 3 && partial->skipped_updates == 1 &&
                    s1_deliverable_weights_allowed(*partial),
                "S1 partially skipped updates remain deliverable");
        require(!account_s1_update_skips(planned, -1) && !account_s1_update_skips(planned, 5),
                "S1 skipped accounting rejects out-of-range counts");
        const auto summary = summarize_s1_updates(17, 0, 4, 0);
        require(summary.planned_updates == 4 && summary.skipped_updates == 4 &&
                    summary.effective_updates == 0 && !s1_deliverable_weights_allowed(summary),
                "S1 runtime summary keeps zero-update state");
        const auto clamped = summarize_s1_updates(-1, -2, -3, -4);
        require(clamped.batches_processed == 0 && clamped.effective_updates == 0 &&
                    clamped.skipped_updates == 0 && clamped.pending_gradients == 0,
                "S1 runtime summary clamps negatives");
    }
}

// ============================================================================
// R06：RVC GAN 检查点（G/D）成对记录、摘要校验与恢复选择
// ============================================================================
void check_rvc_checkpoint_pairs() {
    namespace fs = std::filesystem;
    using namespace rvc::train;
    const auto root = fs::temp_directory_path() / std::format("voc-rvc-pairs-{}", std::random_device{}());
    require(fs::create_directory(root), "create rvc pair fixture");
    struct Cleanup {
        fs::path path;
        ~Cleanup() {
            std::error_code ignored;
            fs::remove_all(path, ignored);
        }
    } cleanup{root};
    const auto touch = [&](const fs::path& dir, const std::string& name, std::string_view bytes) {
        std::ofstream file(dir / fs::path(name), std::ios::binary | std::ios::trunc);
        require(file.good(), "write rvc pair fixture");
        file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        require(file.good(), "write rvc pair fixture bytes");
    };
    const auto record = [&](const fs::path& dir, std::string_view save_id, std::string_view kind,
                            const std::string& name, std::int64_t step, std::int64_t iteration, bool gan) {
        TrainPairRecord value;
        value.save_id = std::string(save_id);
        value.kind = std::string(kind);
        value.global_step = step;
        value.iteration = iteration;
        value.gan_enabled = gan;
        value.filename = name;
        const auto digest = digest_checkpoint_file(dir / fs::path(name));
        require(digest.has_value(), "digest fixture checkpoint");
        value.size = digest->size;
        value.fnv1a64 = digest->fnv1a64;
        return value;
    };
    const auto append = [&](const fs::path& dir, std::vector<TrainPairRecord> records) {
        require(append_train_pair_records(dir, records), "append pair records");
    };
    const auto make_dir = [&](std::string_view name) {
        const fs::path dir = root / fs::path(std::string(name));
        require(fs::create_directory(dir), "create rvc pair scenario dir");
        return dir;
    };

    // 0) 旧目录（没有 train_pairs.txt）→ NoIndex，由调用方走旧逻辑 + judge_checkpoint_pair。
    {
        const auto dir = make_dir("legacy");
        touch(dir, "G_5.pth", "generator-5");
        require(select_train_checkpoint_pair(dir, true).status == TrainPairSelectionStatus::NoIndex,
                "missing index -> NoIndex");
    }
    // 1) 历史非 GAN 仅 G（gan_enabled=false）：要求 GAN 时只恢复 G（LegacyNonGan + 明确 note）。
    {
        const auto dir = make_dir("non-gan");
        touch(dir, "G_5.pth", "generator-5");
        append(dir, {record(dir, "s0", "G", "G_5.pth", 5, 1, false)});
        const auto legacy = select_train_checkpoint_pair(dir, true);
        require(legacy.status == TrainPairSelectionStatus::LegacyNonGan &&
                    legacy.generator.filename() == "G_5.pth" && legacy.discriminator.empty() &&
                    !legacy.note.empty(),
                "non-GAN -> GAN resumes generator only with explicit note");
        const auto without_gan = select_train_checkpoint_pair(dir, false);
        require(without_gan.status == TrainPairSelectionStatus::LatestGenerator &&
                    without_gan.generator.filename() == "G_5.pth",
                "non-GAN request takes latest generator");
    }
    // 2) 完整匹配的 G/D 对；非 GAN 请求只取 G；文件被篡改/截断即发现。
    {
        const auto dir = make_dir("matched");
        touch(dir, "G_10.pth", "generator-10");
        touch(dir, "D_10.pth", "discriminator-10");
        append(dir, {record(dir, "s1", "G", "G_10.pth", 10, 2, true),
                     record(dir, "s1", "D", "D_10.pth", 10, 2, true)});
        const auto matched = select_train_checkpoint_pair(dir, true);
        require(matched.status == TrainPairSelectionStatus::MatchedPair &&
                    matched.generator.filename() == "G_10.pth" &&
                    matched.discriminator.filename() == "D_10.pth" && matched.save_id == "s1" &&
                    matched.global_step == 10 && matched.iteration == 2 && matched.note.empty(),
                "complete pair must be selected without fallback note");
        const auto plain = select_train_checkpoint_pair(dir, false);
        require(plain.status == TrainPairSelectionStatus::LatestGenerator && plain.discriminator.empty(),
                "non-GAN request ignores discriminator");
        // D 损坏（同长度不同内容）：摘要不一致，且没有更早的完整对 → 拒绝。
        touch(dir, "D_10.pth", "discriminator-XX");
        const auto corrupted = select_train_checkpoint_pair(dir, true);
        require(corrupted.status == TrainPairSelectionStatus::MissingDiscriminator &&
                    corrupted.generator.empty() && !corrupted.note.empty(),
                "corrupt discriminator with no earlier pair must be rejected");
        // D 被截断同样拒绝。
        touch(dir, "D_10.pth", "disc");
        require(select_train_checkpoint_pair(dir, true).status == TrainPairSelectionStatus::MissingDiscriminator,
                "truncated discriminator must be rejected");
    }
    // 3) 新 G 配旧 D / 新一对的 D 损坏：回退到上一组完整对，绝不混用。
    {
        const auto dir = make_dir("fallback");
        touch(dir, "G_10.pth", "generator-10");
        touch(dir, "D_10.pth", "discriminator-10");
        append(dir, {record(dir, "s1", "G", "G_10.pth", 10, 1, true),
                     record(dir, "s1", "D", "D_10.pth", 10, 1, true)});
        // 第二次保存：G 落盘成功、D 写失败 → 索引里只有新的 G 记录，没有配对 D 记录。
        touch(dir, "G_20.pth", "generator-20");
        append(dir, {record(dir, "s2", "G", "G_20.pth", 20, 2, true)});
        const auto fallback = select_train_checkpoint_pair(dir, true);
        require(fallback.status == TrainPairSelectionStatus::FallbackPrevious &&
                    fallback.generator.filename() == "G_10.pth" &&
                    fallback.discriminator.filename() == "D_10.pth" && fallback.save_id == "s1" &&
                    !fallback.note.empty() && fallback.note.find("D") != std::string::npos,
                "new G without paired D must fall back to previous complete pair");
        // 第三组：G/D 记录都写了，但 D 文件内容损坏 → 仍回退到 s1。
        touch(dir, "G_30.pth", "generator-30");
        touch(dir, "D_30.pth", "discriminator-30");
        append(dir, {record(dir, "s3", "G", "G_30.pth", 30, 3, true),
                     record(dir, "s3", "D", "D_30.pth", 30, 3, true)});
        touch(dir, "D_30.pth", "discriminator-BAD");
        const auto fallback2 = select_train_checkpoint_pair(dir, true);
        require(fallback2.status == TrainPairSelectionStatus::FallbackPrevious &&
                    fallback2.save_id == "s1" && fallback2.discriminator.filename() == "D_10.pth" &&
                    fallback2.note.find("摘要") != std::string::npos,
                "corrupt D in newest pair must fall back to previous complete pair");
        // 恢复 D_20（合法）后，最新完整对应为 s2。
        touch(dir, "D_20.pth", "discriminator-20");
        append(dir, {record(dir, "s2", "D", "D_20.pth", 20, 2, true)});
        const auto latest = select_train_checkpoint_pair(dir, true);
        require(latest.status == TrainPairSelectionStatus::FallbackPrevious && latest.save_id == "s2" &&
                    latest.generator.filename() == "G_20.pth" &&
                    latest.discriminator.filename() == "D_20.pth",
                "must select newest complete pair even when a newer one is broken");
    }
    // 4) 仅 G（启用 GAN 保存）→ MissingDiscriminator；G 损坏且有更早完整对 → 回退。
    {
        const auto dir = make_dir("only-g");
        touch(dir, "G_10.pth", "generator-10");
        append(dir, {record(dir, "s1", "G", "G_10.pth", 10, 1, true)});
        const auto missing = select_train_checkpoint_pair(dir, true);
        require(missing.status == TrainPairSelectionStatus::MissingDiscriminator && missing.generator.empty(),
                "GAN-enabled G without D must be rejected");
        require(select_train_checkpoint_pair(dir, false).status == TrainPairSelectionStatus::LatestGenerator,
                "non-GAN resume still accepts generator-only directory");
        const auto empty_dir = make_dir("empty");
        require(select_train_checkpoint_pair(empty_dir, true).status == TrainPairSelectionStatus::NoIndex,
                "empty directory has no index");
        touch(empty_dir, "train_pairs.txt", "");
        require(select_train_checkpoint_pair(empty_dir, true).status == TrainPairSelectionStatus::NoCheckpoint,
                "empty index -> NoCheckpoint");
    }
    {
        const auto dir = make_dir("g-corrupt");
        touch(dir, "G_10.pth", "generator-10");
        touch(dir, "D_10.pth", "discriminator-10");
        append(dir, {record(dir, "s1", "G", "G_10.pth", 10, 1, true),
                     record(dir, "s1", "D", "D_10.pth", 10, 1, true)});
        touch(dir, "G_20.pth", "generator-20");
        touch(dir, "D_20.pth", "discriminator-20");
        append(dir, {record(dir, "s2", "G", "G_20.pth", 20, 2, true),
                     record(dir, "s2", "D", "D_20.pth", 20, 2, true)});
        touch(dir, "G_20.pth", "generator-XX");
        const auto fallback = select_train_checkpoint_pair(dir, true);
        require(fallback.status == TrainPairSelectionStatus::FallbackPrevious && fallback.save_id == "s1" &&
                    fallback.generator.filename() == "G_10.pth" &&
                    fallback.note.find("G") != std::string::npos,
                "corrupt newer G falls back to previous complete pair");
    }
    // 5) 记录序列化往返、损坏/截断行忽略；元数据不匹配（同 save_id 但步数不同）拒绝。
    {
        TrainPairRecord value;
        value.save_id = "e3-abc-7";
        value.kind = "D";
        value.global_step = 12345;
        value.iteration = 3;
        value.gan_enabled = true;
        value.filename = "D_12345.pth";
        value.size = 987654321ULL;
        value.fnv1a64 = 0xFEDCBA9876543210ULL;
        const std::string line = format_train_pair_record(value);
        const auto parsed = parse_train_pair_record(line);
        require(parsed && parsed->save_id == value.save_id && parsed->kind == value.kind &&
                    parsed->global_step == 12345 && parsed->iteration == 3 && parsed->gan_enabled &&
                    parsed->filename == "D_12345.pth" && parsed->size == value.size &&
                    parsed->fnv1a64 == value.fnv1a64,
                "pair record roundtrip");
        require(!parse_train_pair_record("garbage").has_value(), "garbage record rejected");
        require(!parse_train_pair_record(line + "\textra").has_value(), "extra field rejected");
        require(!parse_train_pair_record("rvc-train-pair\tv1\ts\tG\t1\t1\t1\t..\\evil.pth\t1\t0000000000000001").has_value(),
                "path traversal filename rejected");
        const auto dir = make_dir("records");
        touch(dir, "G_1.pth", "g");
        touch(dir, "D_1.pth", "d");
        const auto g = record(dir, "s1", "G", "G_1.pth", 1, 1, true);
        const auto d = record(dir, "s1", "D", "D_1.pth", 2, 1, true);   // 步数不匹配的 D 记录
        const std::string index = format_train_pair_record(g) + "\nnot-a-record\n" +
                                  format_train_pair_record(d) + "\npartial-line";
        touch(dir, "train_pairs.txt", index);
        const auto records = read_train_pair_records(dir);
        require(records.size() == 2, "malformed/truncated index lines are ignored");
        const auto mismatch = select_train_checkpoint_pair(dir, true);
        require(mismatch.status == TrainPairSelectionStatus::MissingDiscriminator && mismatch.generator.empty(),
                "mismatched D metadata must be rejected, not mixed");
    }
    // 6) 旧目录元数据判定（训练器加载出的 G/D 元数据 → 同一口径）。
    {
        CheckpointPairMeta matched;
        matched.generator_loadable = true;
        matched.g_gan_enabled = true;
        matched.g_global_step = 10;
        matched.g_iteration = 2;
        matched.discriminator_present = true;
        matched.discriminator_loadable = true;
        matched.d_global_step = 10;
        matched.d_iteration = 2;
        require(judge_checkpoint_pair(matched) == LegacyPairVerdict::MatchedPair, "legacy pair metadata match");
        auto mismatch = matched;
        mismatch.d_global_step = 9;
        require(judge_checkpoint_pair(mismatch) == LegacyPairVerdict::MetadataMismatch,
                "legacy new-G/old-D metadata mismatch");
        auto save_mismatch = matched;
        save_mismatch.g_save_id = "new";
        save_mismatch.d_save_id = "old";
        require(judge_checkpoint_pair(save_mismatch) == LegacyPairVerdict::MetadataMismatch,
                "legacy save_id mismatch");
        auto corrupt = matched;
        corrupt.discriminator_loadable = false;
        require(judge_checkpoint_pair(corrupt) == LegacyPairVerdict::DiscriminatorCorrupt,
                "legacy corrupt D");
        CheckpointPairMeta only_g;
        only_g.generator_loadable = true;
        only_g.g_gan_enabled = false;
        only_g.g_global_step = 10;
        only_g.g_iteration = 2;
        require(judge_checkpoint_pair(only_g) == LegacyPairVerdict::LegacyNonGan,
                "legacy non-GAN -> GAN may start random discriminator");
        auto gan_only_g = only_g;
        gan_only_g.g_gan_enabled = true;
        require(judge_checkpoint_pair(gan_only_g) == LegacyPairVerdict::DiscriminatorMissing,
                "GAN-enabled G without D must not start from random discriminator");
        auto old_format_g = only_g;
        old_format_g.g_gan_enabled = std::nullopt;
        require(judge_checkpoint_pair(old_format_g) == LegacyPairVerdict::LegacyNonGan,
                "old format without gan_enabled and without D keeps legacy non-GAN behavior");
        auto unreadable = matched;
        unreadable.generator_loadable = false;
        require(judge_checkpoint_pair(unreadable) == LegacyPairVerdict::GeneratorUnreadable,
                "legacy unreadable G");
    }
}

int main() {
    try {
        check_steps();
        check_policy();
        check_sampling();
        check_resume();
        check_resume_plan();
        check_s1_publication_plan();
        check_s2_publication_plan();
        check_final_and_best();
        check_publication_hooks_contract();
        check_training_backend_registry();
        check_s1_updates();
        check_rvc_checkpoint_pairs();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
