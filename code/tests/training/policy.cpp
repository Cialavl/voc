import std;
import voc.compute.training;
import voc.compute.rvc;
import gsv.training.control;
import gsv.training.job;
import voc.compute.gsv.manifest;
import voc.data.rvc_manifest;
import gsv.training.gpt;
import gsv.training.publication;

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

int main() {
    try {
        check_steps();
        check_policy();
        check_sampling();
        check_resume();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
