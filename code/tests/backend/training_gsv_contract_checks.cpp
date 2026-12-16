import std;
import gsv.training.api;
import gsv.training.backend;
import gsv.training.job;
import gsv.training.gpt;
import gsv.training.sovits;
import gsv.training.publication;

#include "../../backend/inference/service/inference/gsv/detail/device_policy.h"

// CLI contract checks for the GSV training slice C boundary:
//   * business facades (gsv_training) only dispatch through the installed
//     TrainingBackend port and fail with a clear diagnostic without one;
//   * the backend receives the original request, stop token, progress sink and
//     business-owned PublicationHooks; results/progress/exceptions pass through;
//   * business publication hooks still execute alias switch, pruning and shared
//     weight publishing while the backend stays side-effect free for those steps.

namespace {
using namespace gsv::train;
namespace fs = std::filesystem;

void require(bool ok, std::string_view message) {
    if (!ok) throw std::runtime_error(std::string(message));
}

bool contains(std::string_view text, std::string_view needle) { return text.find(needle) != std::string_view::npos; }

struct TempDirectory {
    explicit TempDirectory(std::string_view tag) {
        static std::atomic<unsigned> counter{0};
        path = fs::temp_directory_path() /
               (std::string("mkvoc-gsv-training-") + std::string(tag) + "-" +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + "-" +
                std::to_string(++counter));
        fs::create_directories(path);
    }
    ~TempDirectory() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
    TempDirectory(const TempDirectory&) = delete;
    TempDirectory& operator=(const TempDirectory&) = delete;
    fs::path path;
};

void write_file(const fs::path& path, std::string_view bytes) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    require(static_cast<bool>(out), "write test file");
}

std::string read_file(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::string bytes;
    for (char byte = 0; in.get(byte);) bytes.push_back(byte);
    return bytes;
}

class FakeBackend final : public TrainingBackend {
public:
    TrainingJobResult run_training_job(const TrainingJobOptions& options, std::stop_token stop,
                                       const TrainingProgressFn& progress,
                                       const PublicationHooks& hooks) override {
        ++job_calls;
        seen_options = options;
        seen_stop = stop;
        seen_progress = progress;
        seen_hooks = hooks;
        if (throw_on_job) throw std::runtime_error("fake backend failure");
        if (progress) {
            progress({.stage = TrainingStage::Batch, .epoch = 2, .epochs = options.epochs, .batch = 3,
                      .batches = 4, .global_step = 17, .loss = 0.125});
        }
        return {.cancelled = cancel_result, .checkpoint = "fake/checkpoint", .weights = "fake/weights"};
    }

    int run_experiment_finetune(S1FinetuneOptions options, const fs::path& experiment, const fs::path& frontend,
                                const PublicationHooks& hooks) override {
        ++s1_calls;
        seen_s1 = std::move(options);
        seen_experiment = experiment;
        seen_frontend = frontend;
        seen_hooks = hooks;
        return experiment_status;
    }

    int run_experiment_finetune(S2FinetuneOptions options, const fs::path& experiment, const fs::path& frontend,
                                const PublicationHooks& hooks) override {
        ++s2_calls;
        seen_s2 = std::move(options);
        seen_experiment = experiment;
        seen_frontend = frontend;
        seen_hooks = hooks;
        return experiment_status;
    }

    int job_calls = 0;
    int s1_calls = 0;
    int s2_calls = 0;
    bool throw_on_job = false;
    bool cancel_result = false;
    int experiment_status = 0;
    TrainingJobOptions seen_options;
    std::stop_token seen_stop;
    TrainingProgressFn seen_progress;
    PublicationHooks seen_hooks;
    S1FinetuneOptions seen_s1;
    S2FinetuneOptions seen_s2;
    fs::path seen_experiment;
    fs::path seen_frontend;
};

void check_missing_backend_diagnostic() {
    uninstall_training_backend();
    require(!training_backend(), "registry must be empty before installation");
    bool require_threw = false;
    try {
        (void)require_training_backend();
    } catch (const std::runtime_error& error) {
        require_threw = contains(error.what(), "尚未安装") && contains(error.what(), "voc_gsv_training_backend");
    }
    require(require_threw, "require_training_backend must explain the missing backend");

    bool job_threw = false;
    try {
        (void)run_training_job({}, {}, {});
    } catch (const std::runtime_error& error) {
        job_threw = contains(error.what(), "训练后端尚未安装");
    }
    require(job_threw, "run_training_job without backend must fail clearly");

    bool s1_threw = false;
    try {
        (void)run_experiment_finetune(S1FinetuneOptions{}, "exp", "frontend");
    } catch (const std::runtime_error& error) {
        s1_threw = contains(error.what(), "训练后端尚未安装");
    }
    require(s1_threw, "S1 run_experiment_finetune without backend must fail clearly");

    bool s2_threw = false;
    try {
        (void)run_experiment_finetune(S2FinetuneOptions{}, "exp", "frontend");
    } catch (const std::runtime_error& error) {
        s2_threw = contains(error.what(), "训练后端尚未安装");
    }
    require(s2_threw, "S2 run_experiment_finetune without backend must fail clearly");

    // Cancelled requests keep the legacy early return and never require a backend.
    std::stop_source stop;
    stop.request_stop();
    const auto cancelled = run_training_job({}, stop.get_token(), {});
    require(cancelled.cancelled && cancelled.checkpoint.empty() && cancelled.weights.empty(),
            "already-cancelled job must return cancelled without a backend");
}

void check_job_dispatch() {
    uninstall_training_backend();
    auto fake = std::make_shared<FakeBackend>();
    install_training_backend(fake);
    require(training_backend() == fake, "installed backend is visible");

    TrainingJobOptions options;
    options.kind = TrainingKind::S2Full;
    options.version = TrainingVersion::Dev;
    options.dataset = "dataset-dir";
    options.output = "output-dir";
    options.epochs = 6;
    options.batch = 3;
    options.save_every = 2;
    options.lora_rank = 64;
    options.max_steps = 77;
    options.amp = AmpMode::Off;
    options.devices = "cpu";
    std::stop_source stop;
    std::vector<TrainingProgress> observed;
    const auto result = run_training_job(options, stop.get_token(), [&](const TrainingProgress& update) {
        observed.push_back(update);
    });
    require(fake->job_calls == 1, "facade must call the installed backend once");
    require(fake->seen_options.kind == TrainingKind::S2Full && fake->seen_options.version == TrainingVersion::Dev &&
                fake->seen_options.dataset == options.dataset && fake->seen_options.output == options.output &&
                fake->seen_options.epochs == 6 && fake->seen_options.batch == 3 &&
                fake->seen_options.save_every == 2 && fake->seen_options.max_steps == 77 &&
                fake->seen_options.amp == AmpMode::Off && fake->seen_options.devices == "cpu",
            "job options must pass through unchanged");
    require(fake->seen_stop.stop_possible() && !fake->seen_stop.stop_requested(), "stop token must pass through");
    require(observed.size() == 1 && observed[0].stage == TrainingStage::Batch && observed[0].epoch == 2 &&
                observed[0].global_step == 17 && observed[0].loss == 0.125,
            "progress callback must pass through");
    require(!result.cancelled && result.checkpoint == "fake/checkpoint" && result.weights == "fake/weights",
            "backend result must pass through");
    require(static_cast<bool>(fake->seen_hooks.lightning_checkpoint_saved) &&
                static_cast<bool>(fake->seen_hooks.checkpoint_saved) &&
                static_cast<bool>(fake->seen_hooks.publish_weights),
            "business facade must inject all publication hooks");

    fake->cancel_result = true;
    const auto cancelled = run_training_job(options, {}, {});
    require(cancelled.cancelled && fake->job_calls == 2, "cancelled backend result must pass through");

    fake->throw_on_job = true;
    bool propagated = false;
    try {
        (void)run_training_job(options, {}, {});
    } catch (const std::runtime_error& error) {
        propagated = contains(error.what(), "fake backend failure");
    }
    require(propagated && fake->job_calls == 3, "backend exceptions must propagate to the caller");

    // Replacing the installed implementation is atomic from the facade's point of view.
    auto replacement = std::make_shared<FakeBackend>();
    install_training_backend(replacement);
    require(training_backend() == replacement, "install_training_backend replaces the current backend");
    (void)run_training_job(options, {}, {});
    require(replacement->job_calls == 1 && fake->job_calls == 3, "calls go to the replacement backend");
}

void check_experiment_dispatch() {
    uninstall_training_backend();
    auto fake = std::make_shared<FakeBackend>();
    install_training_backend(fake);

    S1FinetuneOptions s1;
    s1.version = "v5dev";
    s1.epochs = 5;
    s1.experiment_name = "s1-exp";
    fake->experiment_status = 0;
    require(run_experiment_finetune(s1, "experiment-s1", "frontend-s1") == 0, "S1 experiment status passes through");
    require(fake->s1_calls == 1 && fake->s2_calls == 0, "S1 overload dispatches to S1 backend entry");
    require(fake->seen_s1.version == "v5dev" && fake->seen_s1.epochs == 5 &&
                fake->seen_s1.experiment_name == "s1-exp" && fake->seen_experiment == "experiment-s1" &&
                fake->seen_frontend == "frontend-s1",
            "S1 experiment arguments pass through");
    require(static_cast<bool>(fake->seen_hooks.publish_weights), "S1 experiment receives publication hooks");

    S2FinetuneOptions s2;
    s2.lora_version = "v5dev";
    s2.lora_rank = 32;
    s2.epochs = 2;
    s2.experiment_name = "s2-exp";
    fake->experiment_status = 3;
    require(run_experiment_finetune(s2, "experiment-s2", "frontend-s2") == 3, "S2 experiment status passes through");
    require(fake->s1_calls == 1 && fake->s2_calls == 1, "S2 overload dispatches to S2 backend entry");
    require(fake->seen_s2.lora_version == "v5dev" && fake->seen_s2.lora_rank == 32 &&
                fake->seen_s2.epochs == 2 && fake->seen_experiment == "experiment-s2" &&
                fake->seen_frontend == "frontend-s2",
            "S2 experiment arguments pass through");
    require(static_cast<bool>(fake->seen_hooks.checkpoint_saved), "S2 experiment receives publication hooks");
}

void check_business_publication_hooks() {
    uninstall_training_backend();
    auto fake = std::make_shared<FakeBackend>();
    install_training_backend(fake);
    (void)run_training_job({}, {}, {});

    TempDirectory temp("hooks");
    const auto shared_dir = temp.path / "shared";
    const auto local_weight = temp.path / "local" / "SoVITS_weights_v5dev.pth";
    write_file(local_weight, "weights-payload");
    const auto shared = fake->seen_hooks.publish_weights(InferenceWeightEvent{
        .kind = TrainingKind::S2Lora,
        .format = InferenceWeightEvent::Format::SovitsLora,
        .local_path = local_weight,
        .save_weight_dir = shared_dir,
        .family = "SoVITS",
        .version = "v5dev",
        .filename = "exp_e3_s120_l16.pth",
    });
    require(shared == shared_dir / "exp_e3_s120_l16.pth" && fs::is_regular_file(shared),
            "business hook publishes shared inference weights");
    require(read_file(shared) == "weights-payload", "published shared weight bytes are preserved");

    const auto output = temp.path / "out";
    write_file(output / "G_10.pth", "old");
    write_file(output / "G_20.pth", "keep");
    write_file(output / "notes.txt", "unrelated");
    fake->seen_hooks.checkpoint_saved(SavedCheckpointEvent{
        .kind = TrainingKind::S2Full,
        .checkpoint = output / "G_20.pth",
        .prefix = "G_",
        .suffix = ".pth",
        .prune_old = true,
    });
    require(!fs::exists(output / "G_10.pth") && fs::exists(output / "G_20.pth") && fs::exists(output / "notes.txt"),
            "business checkpoint_saved hook prunes old numbered checkpoints only");

    const auto ckpt_dir = output / "ckpt";
    write_file(ckpt_dir / "epoch=1-step=9.ckpt", "old-lightning");
    write_file(ckpt_dir / "epoch=2-step=17.ckpt", "new-lightning");
    fake->seen_hooks.lightning_checkpoint_saved(LightningCheckpointEvent{
        .target = ckpt_dir / "epoch=2-step=17.ckpt",
        .alias = ckpt_dir / "last.ckpt",
        .prune_old = true,
    });
    require(!fs::exists(ckpt_dir / "epoch=1-step=9.ckpt") && fs::exists(ckpt_dir / "epoch=2-step=17.ckpt"),
            "business lightning hook prunes old lightning checkpoints");
    require(fs::is_regular_file(ckpt_dir / "last.ckpt") && read_file(ckpt_dir / "last.ckpt") == "new-lightning",
            "business lightning hook switches last.ckpt alias");
}

void check_log_directory_and_uninstall() {
    require(training_log_directory("exp", TrainingKind::S1, TrainingVersion::Turbo, 0) == fs::path("exp") / "logs_s1_v5turbo",
            "S1 log directory");
    require(training_log_directory("exp", TrainingKind::S2Lora, TrainingVersion::Dev, 32) ==
                fs::path("exp") / "logs_s2_v5dev_lora_32",
            "S2 LoRA log directory");
    require(training_log_directory("exp", TrainingKind::S2Full, TrainingVersion::Turbo, 7) ==
                fs::path("exp") / "logs_s2_v5turbo",
            "S2 full log directory");

    uninstall_training_backend();
    require(!training_backend(), "uninstall clears the backend");
    bool threw = false;
    try {
        (void)run_training_job({}, {}, {});
    } catch (const std::runtime_error& error) {
        threw = contains(error.what(), "尚未安装");
    }
    require(threw, "uninstalled backend is rejected with diagnostic");
    install_training_backend(nullptr);
    require(!training_backend(), "installing nullptr clears the backend");
}

// R05：GPU 训练 ABI 的六个路径字段必须以 UTF-8 显式解码（Windows 上
// std::filesystem::path(std::string) 按 ANSI 代码页解释，会误解中文/非本地码页字符）。
void check_training_abi_utf8_paths() {
    const TrainingAbiPaths paths{
        .dataset = "D:/训练 数据/数据集-テスト-😀",
        .frontend = "D:/训练 数据/前端 frontend",
        .train_models = "D:/训练 数据/训练模型-ｶﾀｶﾅ",
        .sovits_base = "D:/训练 数据/SoVITS 底模 v5",
        .output = "D:/训练 数据/输出",
        .resume_from = "D:/训练 数据/断点 e3.ckpt",
    };
    TrainingJobOptions options;
    assign_training_abi_paths(options, paths);
    require(options.dataset.wstring() == L"D:/训练 数据/数据集-テスト-😀", "dataset UTF-8 decode");
    require(options.frontend.wstring() == L"D:/训练 数据/前端 frontend", "frontend UTF-8 decode");
    require(options.train_models.wstring() == L"D:/训练 数据/训练模型-ｶﾀｶﾅ", "train_models UTF-8 decode");
    require(options.sovits_base.wstring() == L"D:/训练 数据/SoVITS 底模 v5", "sovits_base UTF-8 decode");
    require(options.output.wstring() == L"D:/训练 数据/输出", "output UTF-8 decode");
    require(options.resume_from.wstring() == L"D:/训练 数据/断点 e3.ckpt", "resume_from UTF-8 decode");

    // 回传路径（进度/结果/诊断）必须转回同一 UTF-8 文本，保证宿主展示与断点恢复一致。
    require(training_path_to_utf8(options.dataset) == paths.dataset, "dataset UTF-8 round-trip");
    require(training_path_to_utf8(options.frontend) == paths.frontend, "frontend UTF-8 round-trip");
    require(training_path_to_utf8(options.train_models) == paths.train_models, "train_models UTF-8 round-trip");
    require(training_path_to_utf8(options.sovits_base) == paths.sovits_base, "sovits_base UTF-8 round-trip");
    require(training_path_to_utf8(options.output) == paths.output, "output UTF-8 round-trip");
    require(training_path_to_utf8(options.resume_from) == paths.resume_from, "resume_from UTF-8 round-trip");

    // 空路径字段（如未启用续训）保持为空，不制造 "." 或非法字节。
    TrainingJobOptions empty;
    assign_training_abi_paths(empty, TrainingAbiPaths{});
    require(empty.dataset.empty() && empty.resume_from.empty(), "empty ABI path stays empty");
    require(training_path_to_utf8(empty.dataset).empty(), "empty path converts to empty text");
}

// R13：设备查询分层，以及从请求说明解析可展示的执行设备标识。
void check_training_device_diagnostics() {
    using enum TrainingGpuDeviceState;
    require(classify_training_gpu_device({}) == PluginMissing, "missing plugin state");
    require(classify_training_gpu_device({.plugin_present = true}) == ApiMismatch, "api version mismatch state");
    require(classify_training_gpu_device({.plugin_present = true, .api_version_ok = true}) == MissingExports,
            "missing exports state");
    require(classify_training_gpu_device(
                {.plugin_present = true, .api_version_ok = true, .exports_ok = true}) == NoCudaDevice,
            "no cuda device state");
    require(classify_training_gpu_device({.plugin_present = true,
                                          .api_version_ok = true,
                                          .exports_ok = true,
                                          .cuda_available = true}) == Available,
            "available state");
    require(training_gpu_device_state_name(Available) == "available", "state name stable");
    require(training_gpu_device_state_name(NoCudaDevice) == "no-cuda-device", "device state name stable");

    const auto auto_label = training_device_label("");
    require(auto_label.label == "cuda" && auto_label.device_index == -1, "auto device label");
    const auto cpu_label = training_device_label("cpu");
    require(cpu_label.label == "cpu" && cpu_label.device_index == -1, "cpu device label");
    const auto explicit_label = training_device_label("cuda:3");
    require(explicit_label.label == "cuda:3" && explicit_label.device_index == 3, "explicit cuda label");
    const auto multi_label = training_device_label("2,1");
    require(multi_label.label == "cuda:2" && multi_label.device_index == 2, "first rank device label");
    const auto unknown_label = training_device_label("weird");
    require(unknown_label.label == "weird" && unknown_label.device_index == -1, "unknown device spec preserved");
}

// R14：请求设备策略跨 ABI 的纯规则。显式编号必须保留；旧插件必须报明确错误而不是改自动。
void check_synthesis_device_policy_mapping() {
    using voc::inference::detail::GsvGpuDevicePolicyError;
    using voc::inference::detail::map_synthesis_gpu_device_policy;
    const auto explicit_policy = map_synthesis_gpu_device_policy(3, false, true);
    require(explicit_policy.ok && !explicit_policy.automatic_device && explicit_policy.device_index == 3 &&
                explicit_policy.error == GsvGpuDevicePolicyError::None && explicit_policy.message == nullptr,
            "explicit device index must be preserved");
    const auto automatic_policy = map_synthesis_gpu_device_policy(0, true, true);
    require(automatic_policy.ok && automatic_policy.automatic_device, "automatic device policy kept");
    const auto auto_on_old_plugin = map_synthesis_gpu_device_policy(0, true, false);
    require(auto_on_old_plugin.ok && auto_on_old_plugin.automatic_device,
            "legacy plugin still supports automatic device");
    const auto explicit_on_old_plugin = map_synthesis_gpu_device_policy(0, false, false);
    require(!explicit_on_old_plugin.ok &&
                explicit_on_old_plugin.error == GsvGpuDevicePolicyError::PluginUnsupported &&
                explicit_on_old_plugin.message != nullptr &&
                contains(explicit_on_old_plugin.message, "不支持指定 CUDA 设备编号"),
            "legacy plugin must reject explicit device instead of silently using auto");
    const auto negative = map_synthesis_gpu_device_policy(-1, false, true);
    require(!negative.ok && negative.error == GsvGpuDevicePolicyError::InvalidDeviceIndex &&
                negative.invalid_index == -1,
            "negative device index rejected");
    const auto too_large = map_synthesis_gpu_device_policy(32, false, true);
    require(!too_large.ok && too_large.error == GsvGpuDevicePolicyError::InvalidDeviceIndex &&
                too_large.invalid_index == 32,
            "out-of-range device index rejected");
}

// R22：独立取消监视线程把宿主取消转发到内部停止源，析构/stop_now 汇合后不再回调。
void check_s2_training_stages() {
    TempDirectory tmp("s2-stages");
    TrainingJobOptions options;
    options.dataset = tmp.path / u8"实验";
    fs::create_directory(options.dataset);
    options.output = tmp.path;
    options.amp = AmpMode::On;
    options.sovits_base = "base";
    const TrainingStages stages{
        [](const TrainingControl&) { return 0; }, nullptr,
        [](const S2FinetuneOptions& train, const TrainingControl& control, const PublicationHooks&) {
            require(train.amp == AmpMode::On && train.experiment_name == "实验", "S2 job mapping");
            require((train.lora_rank ? train.lora_base : train.full_base) == "base", "S2 base mapping");
            control.notify({.stage = TrainingStage::Loading, .device = "cuda:1"});
            control.notify({.stage = TrainingStage::Saving, .global_step = 123,
                            .skipped_updates = train.resume_from.empty() ? 3 : 0});
            return kTrainingNoEffectiveUpdate;
        }};
    for (const auto kind : {TrainingKind::S2Full, TrainingKind::S2Lora}) {
        options.kind = kind;
        for (const bool resumed : {false, true}) {
            options.resume_from = resumed ? "finished.ckpt" : "";
            const auto result = run_training_stages(options, tmp.path, {}, {}, {}, stages);
            require(!result.cancelled && !result.training_effective && !result.deliverable &&
                    result.weights.empty() && result.checkpoint.empty() && result.device == "cuda:1" &&
                    result.effective_updates == 0 && result.skipped_updates == (resumed ? 0 : 3),
                    "all skipped or resumed completed S2 must not publish historical steps");
        }
    }
}

void check_training_results() {
    TrainingJobResult result;
    result.observe({.stage = TrainingStage::Loading, .device = "cuda:2"});
    result.observe({.stage = TrainingStage::Saving, .global_step = 800, .skipped_updates = 2});
    result.observe({.stage = TrainingStage::Published, .checkpoint = "diagnostic.pt"});
    result.finish(false);
    require(!result.training_effective && !result.deliverable && result.skipped_updates == 2 &&
            result.device == "cuda:2" && result.weights.empty(), "zero updates after resume");
    result.observe({.stage = TrainingStage::Batch, .effective_updates = 1, .skipped_updates = 2});
    result.observe({.stage = TrainingStage::Published, .weights = "trained.pth"});
    result.finish(false);
    require(result.training_effective && result.deliverable && result.effective_updates == 1 &&
            result.skipped_updates == 2, "publishing must not erase counters");
}

void check_training_cancel_watcher() {
    std::stop_source source;
    std::atomic<int> polls{0};
    {
        TrainingCancelWatcher watcher(source, [&polls] { return polls.fetch_add(1) + 1 >= 2; },
                                      std::chrono::milliseconds(5));
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (!source.get_token().stop_requested() && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        require(source.get_token().stop_requested(), "watcher must request the internal stop source");
        require(watcher.requested(), "watcher must report the observed host cancellation");
        watcher.stop_now();
        const int after_stop = polls.load();
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        require(polls.load() == after_stop, "host callback must not run after stop_now");
    }

    std::stop_source quiet;
    std::atomic<int> quiet_polls{0};
    {
        TrainingCancelWatcher watcher(quiet, [&quiet_polls] {
            quiet_polls.fetch_add(1);
            return false;
        }, std::chrono::milliseconds(5));
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
        require(!watcher.requested() && !quiet.get_token().stop_requested(), "no cancellation without host request");
    }
    const int joined = quiet_polls.load();
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    require(quiet_polls.load() == joined, "destructor must join the watcher thread");

    require(classify_training_run_terminal(false, true, false, false) == TrainingRunTerminal::Completed,
            "terminal completed");
    require(classify_training_run_terminal(false, true, true, true) ==
                TrainingRunTerminal::CompletedAfterCancelRequest,
            "terminal completed after cancel request");
    require(classify_training_run_terminal(false, false, true, false) == TrainingRunTerminal::Stopped,
            "terminal stopped before publish");
    require(classify_training_run_terminal(false, false, true, true) == TrainingRunTerminal::StoppedAfterPublish,
            "terminal stopped after publish");
    require(classify_training_run_terminal(true, false, false, false) == TrainingRunTerminal::Failed,
            "terminal failed");
}

} // namespace

int main() {
    try {
        check_missing_backend_diagnostic();
        check_job_dispatch();
        check_experiment_dispatch();
        check_business_publication_hooks();
        check_log_directory_and_uninstall();
        check_training_abi_utf8_paths();
        check_training_device_diagnostics();
        check_synthesis_device_policy_mapping();
        check_s2_training_stages();
        check_training_results();
        check_training_cancel_watcher();
        std::println("gsv training contract checks: pass");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "gsv training contract checks failed: " << error.what() << '\n';
        return 1;
    }
}
