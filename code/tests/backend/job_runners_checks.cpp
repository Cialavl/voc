import std;
import gsv;
import voc.tasks.job;
import voc.training.service;
import voc.workflows.workshop.voice_export;
import voc.workflows.workshop.project.slice_project;
import voc.longcat.profile;
import voc.workflows.workshop.data_job;
import voc.workflows.workshop.slicing;
import voc.workflows.enhancement.separation_job;
import voc.inference.service.enhancement.denoise;

// CLI checks for the task-control runner migration: TrainingJob, FactoryRunner,
// DataJob, SeparationJob and gsv::Runner on tasks::Job. No GUI/GPU/model weights
// are used; every job is a deterministic fast validation/failure path or an
// empty/missing directory run.

namespace {

void require(bool condition, std::string_view message) {
    if (!condition) throw std::runtime_error(std::string(message));
}

template<class Predicate>
bool wait_until(Predicate predicate, std::chrono::milliseconds timeout = std::chrono::seconds(10)) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline) {
        if (predicate()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return predicate();
}

std::string path_text(const std::filesystem::path& path) {
    const auto text = path.generic_u8string();
    return std::string(reinterpret_cast<const char*>(text.data()), text.size());
}

std::filesystem::path unique_temp_path(std::string_view tag) {
    return std::filesystem::temp_directory_path() /
        (std::string("voc-runner-checks-") + std::string(tag) + "-" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
}

struct TempCleanup {
    std::filesystem::path path;
    ~TempCleanup() {
        std::error_code error;
        std::filesystem::remove_all(path, error);
    }
};

void check_slice_reexport() {
    namespace fs = std::filesystem;
    const auto root = unique_temp_path("slices");
    TempCleanup cleanup{root};
    const auto gsv = root / "gsv";
    const auto role = root / "test";
    fs::create_directories(gsv);
    voc::SliceProject project;
    project.pcm = voc::SliceSamples::analyze(std::vector<float>(4 * voc::SliceProject::kEditRate, 0.15f));
    project.character = "test";
    project.cuts = {{1, 0., 1., "A"}, {2, 1.2, 2.2, "B"}, {3, 2.6, 3.6, "C"}};
    project.recheck();
    std::string error;
    const auto export_both = [&] {
        if (!project.export_gsv(path_text(gsv), "spk", "zh", error) ||
            !project.export_longcat(path_text(root), "test", error)) throw std::runtime_error(error);
    };
    export_both();
    require(fs::exists(gsv / "spk_3.wav") && fs::exists(role / "3_2600ms" / "source.wav"),
            "initial export must write all three cuts");
    std::ofstream(gsv / "other_3.wav") << "user";
    std::ofstream(role / "2_1200ms" / "notes.txt") << "user";
    fs::copy(role / "1_0ms", role / "99_0ms", fs::copy_options::recursive);
    project.cuts.erase(project.cuts.begin() + 1);
    project.cuts.back().start = 2.7;
    project.recheck();
    export_both();
    require(!fs::exists(gsv / "spk_3.wav") && !fs::exists(role / "3_2600ms") &&
            !fs::exists(role / "2_1200ms" / "source.wav"), "old owned cuts must be retired");
    require(fs::exists(gsv / "other_3.wav") && fs::exists(role / "2_1200ms" / "notes.txt") &&
            fs::exists(role / "99_0ms" / "from.txt"), "untracked files must survive re-export");
    voc::SliceProject imported;
    require(imported.import_slice_output(path_text(root), "test", error) && imported.cuts.size() == 2 &&
            imported.cuts.back().text == "C", "reimport must see only the new snapshot");
    std::ofstream(gsv / "spk_2.wav", std::ios::trunc) << "user";
    project.cuts.pop_back();
    project.recheck();
    require(project.export_gsv(path_text(gsv), "spk", "zh", error) && fs::file_size(gsv / "spk_2.wav") == 4,
            "manual replacements must not be retired");
    fs::rename(role / "cuts.json", role / "previous.json");
    fs::create_directory(role / "cuts.json");
    require(!project.export_longcat(path_text(root), "test", error) &&
            fs::exists(role / "2_2700ms" / "source.wav"), "failed snapshot must preserve previous cuts");

    const auto output = path_text(root / "rollback.txt");
    std::ofstream(root / "rollback.txt") << "old";
    voc::StagedOutput staged;
    require(staged.stage_text(output, "replacement", error), "cannot stage rollback fixture");
    // 在备份阶段撤下暂存文件，让正式替换失败，检查已备份的原文件能恢复。
    staged.retire(staged.staged_path(output, error));
    require(!staged.commit(error) && fs::file_size(root / "rollback.txt") == 3, "rollback lost old content");

    const auto file = root / "profile.pt";
    const auto info = voc::longcat::profile::write_profile(std::vector<float>(4800, 0.05f), 480, 1, path_text(file));
    require(voc::longcat::profile::has_profile_archive(file) &&
            voc::longcat::profile::verify_profile(path_text(file), info.frames, error), "actual profile must pass preflight and load");
    std::println("[ok] slice replacement, rollback, reimport and real LongCat profile");
}

void check_training_job_failure_and_restart() {
    voc::TrainingJob job;
    {
        const auto snap = job.snapshot();
        require(!snap.running && !snap.cancelling && !snap.completed && !snap.cancelled,
                "new TrainingJob must be idle");
        require(!job.busy(), "new TrainingJob must not be busy");
        require(job.drain().empty(), "new TrainingJob must have no events");
        job.cancel();
        require(!job.busy(), "idle cancel must not mark TrainingJob busy");
    }
    for (int round = 0; round < 2; ++round) {
        gsv::train::TrainingJobOptions options;
        job.start(options, "bad-options", false);
        require(wait_until([&] { return !job.busy() && !job.snapshot().running; }),
                "TrainingJob failure did not settle");
        const auto snap = job.snapshot();
        require(!snap.running && !snap.cancelling, "TrainingJob failure must clear running/cancelling");
        require(!snap.completed && !snap.cancelled, "TrainingJob failure must not report completed/cancelled");
        require(snap.job == "bad-options", "TrainingJob failure must preserve the job label");
        require(snap.device.empty(), "invalid options must not claim a device before loading a model");
        require(snap.error.find("请提供训练数据集") != std::string::npos, "TrainingJob failure error lost");
        require(snap.message.starts_with("训练失败"), "TrainingJob failure message wrong");
        auto events = job.drain();
        require(events.size() == 1, "TrainingJob failure should enqueue exactly one event");
        require(events.front().level == 4 && events.front().notify,
                "TrainingJob failure event level/notify wrong");
        require(events.front().text.starts_with("GSV 训练失败："), "TrainingJob failure event text wrong");
        require(job.drain().empty(), "TrainingJob drain must consume events");
        job.cancel();
        require(!job.busy(), "cancel after TrainingJob failure must be a no-op");
    }
    if (!voc::query_training_devices(voc::TrainingModel::Gsv).cuda) {
        gsv::train::TrainingJobOptions options;
        job.start(std::move(options), "gpu-unavailable", true);
        require(wait_until([&] { return !job.busy() && !job.snapshot().running; }),
                "GPU TrainingJob failure did not settle");
        const auto snap = job.snapshot();
        require(!snap.running && !snap.cancelling && !snap.completed && !snap.cancelled,
                "GPU TrainingJob failure flags wrong");
        require(snap.error.find("CUDA") != std::string::npos, "GPU TrainingJob failure should explain missing CUDA");
        require(snap.message.starts_with("训练失败"), "GPU TrainingJob failure message wrong");
        auto events = job.drain();
        require(events.size() == 1 && events.front().notify && events.front().level == 4,
                "GPU TrainingJob failure event wrong");
        job.cancel();
        require(!job.busy(), "cancel after GPU TrainingJob failure must be a no-op");
    }
    // Destruction right after start (without polling) must cancel and join cleanly.
    {
        voc::TrainingJob scoped;
        gsv::train::TrainingJobOptions options;
        scoped.start(std::move(options), "destroyed-in-flight", false);
    }
    std::println("[ok] TrainingJob failure status/events, restart and idle/destructor semantics");
}

void check_factory_runner_lifecycle() {
    namespace fs = std::filesystem;
    const auto root = unique_temp_path("factory");
    TempCleanup cleanup{root};
    fs::create_directories(root / "empty_raw");

    voc::FactoryRunner runner;
    require(!runner.running(), "new FactoryRunner must not be running");
    require(runner.drain_lines().empty(), "new FactoryRunner must have no lines");
    voc::FactoryProgress progress;
    require(!runner.take_progress(progress), "new FactoryRunner must have no progress");
    require(runner.take_partials().empty(), "new FactoryRunner must have no partials");
    voc::vocsp::Summary summary;
    require(!runner.take_summary(summary), "new FactoryRunner must have no summary");
    runner.cancel();
    require(!runner.running(), "idle cancel must not start FactoryRunner");

    // Missing raw directory: generate returns a summary with one error and one level-4 log.
    {
        voc::vocsp::Options options;
        options.raw_dir = path_text(root / "missing_raw");
        options.voices_dir = path_text(root / "voices_missing");
        require(runner.start(options), "FactoryRunner start should be accepted");
        bool taken = false;
        require(wait_until([&] { return (taken = runner.take_summary(summary)); }),
                "FactoryRunner did not publish a summary");
        require(taken && summary.errors.size() == 1, "missing raw directory should report one error");
        require(summary.errors.front().find("素材目录不存在") != std::string::npos,
                "missing raw directory error text lost");
        require(!summary.cancelled && summary.failed == 0, "missing raw directory summary flags wrong");
        require(!runner.running(), "running() must be false once take_summary observed the terminal summary");
        auto lines = runner.drain_lines();
        require(lines.size() == 1 && lines.front().level == 4, "missing raw directory should queue one error log");
        require(lines.front().text.find("素材目录不存在") != std::string::npos, "error log text lost");
        require(runner.drain_lines().empty(), "drain_lines must consume queued lines");
        require(!runner.take_summary(summary), "summary must be consumed once");
    }
    // Existing but empty raw directory: normal completion, warning log, no errors; buffers reset from last run.
    {
        voc::vocsp::Options options;
        options.raw_dir = path_text(root / "empty_raw");
        options.voices_dir = path_text(root / "voices");
        require(runner.start(options), "FactoryRunner second start should be accepted");
        bool taken = false;
        require(wait_until([&] { return (taken = runner.take_summary(summary)); }),
                "FactoryRunner second summary missing");
        require(taken && summary.errors.empty() && summary.characters == 0, "empty raw directory summary wrong");
        require(!summary.cancelled && !runner.running(), "empty raw directory should complete normally");
        auto lines = runner.drain_lines();
        require(lines.size() == 1 && lines.front().level == 3, "empty raw directory should queue one warning log");
        require(lines.front().text.find("没有找到角色目录") != std::string::npos, "warning log text lost");
        require(!runner.take_summary(summary), "second summary must be consumed once");
        require(runner.take_partials().empty() && !runner.take_progress(progress), "empty run must not invent progress/partials");
    }
    // Immediate cancel after start must not corrupt or wedge the slot; the summary still arrives.
    {
        voc::vocsp::Options options;
        options.raw_dir = path_text(root / "missing_raw");
        options.voices_dir = path_text(root / "voices_cancel");
        require(runner.start(options), "FactoryRunner cancel-check start should be accepted");
        runner.cancel();
        bool taken = false;
        require(wait_until([&] { return (taken = runner.take_summary(summary)); }),
                "cancelled FactoryRunner did not publish a summary");
        require(taken && summary.errors.size() == 1, "cancelled run summary lost");
        require(!runner.running(), "cancelled FactoryRunner must settle");
        (void)runner.drain_lines();
    }
    // Destruction with an in-flight job must cancel and join without hanging.
    {
        voc::FactoryRunner scoped;
        voc::vocsp::Options options;
        options.raw_dir = path_text(root / "missing_raw");
        options.voices_dir = path_text(root / "voices_scope");
        require(scoped.start(options), "scoped FactoryRunner start should be accepted");
    }
    std::println("[ok] FactoryRunner events/summary reset, cancel and destructor semantics");
}

void check_data_job_failure_paths() {
    voc::DataJob job;
    {
        const auto snap = job.snapshot();
        require(!snap.running && !snap.cancelling && snap.message.empty(), "new DataJob must be idle");
        job.cancel();
        require(!job.snapshot().running, "idle cancel must not start DataJob");
    }
    job.fail("synchronous setup failure");
    {
        const auto snap = job.snapshot();
        require(!snap.running && !snap.cancelling, "fail() must clear running/cancelling");
        require(snap.last_error == "synchronous setup failure", "fail() must keep the error text");
        require(!snap.message.empty() && snap.message != "正在扫描输入", "fail() must publish a failure message");
    }
    for (int round = 0; round < 2; ++round) {
        gsv::train::SliceOptions request;  // empty input/output -> run_slice_audio rejects the request
        job.start(std::move(request));
        require(wait_until([&] { return !job.snapshot().running; }), "DataJob failure did not settle");
        const auto snap = job.snapshot();
        require(!snap.running && !snap.cancelling, "DataJob failure flags wrong");
        require(snap.last_error.find("--slice-audio 需要 --input 和 --out") != std::string::npos,
                "DataJob failure error text lost");
        require(!snap.message.empty() && snap.message != "正在扫描输入", "DataJob failure message not updated");
        job.cancel();
        require(!job.snapshot().running, "cancel after DataJob failure must be a no-op");
    }
    job.fail("late fail");
    require(job.snapshot().last_error == "late fail", "fail() after async failure lost its message");
    {
        voc::DataJob scoped;
        gsv::train::SliceOptions request;
        scoped.start(std::move(request));
    }
    std::println("[ok] DataJob async failure snapshot/message and repeated start semantics");
}

void check_separation_job_failure_and_restart() {
    const auto root = unique_temp_path("separation");
    voc::SeparationJob job;
    require(!job.snapshot().running, "new SeparationJob must be idle");
    require(!voc::SeparationJob::presets().empty(), "SeparationJob presets must not be empty");
    job.cancel();
    require(!job.snapshot().running, "idle cancel must not start SeparationJob");
    {
        voc::SeparationRequest invalid;
        invalid.weights = path_text(root / "unused.pt");
        job.start(invalid);  // empty input and primary -> ignored before touching the slot
        const auto snap = job.snapshot();
        require(!snap.running && snap.message.empty() && snap.error.empty(),
                "invalid SeparationRequest must not start a job or alter the snapshot");
    }
    for (int round = 0; round < 2; ++round) {
        voc::SeparationRequest request;
        request.input = path_text(root / "missing.wav");
        request.primary = path_text(root / "vocals.wav");
        request.secondary = path_text(root / "instrumental.wav");
        request.weights = path_text(root / "missing.weights.ckpt");
        request.models = path_text(root / "models");
        job.start(std::move(request));
        require(wait_until([&] { return !job.snapshot().running; }), "SeparationJob failure did not settle");
        const auto snap = job.snapshot();
        require(!snap.running, "SeparationJob failure still running");
        require(snap.message == "分离失败", "SeparationJob failure message wrong: " + snap.message);
        require(snap.error == "输入路径无效", "SeparationJob failure error lost: " + snap.error);
        require(snap.progress == 0.0f, "SeparationJob failure progress changed");
        job.cancel();
        require(!job.snapshot().running, "cancel after SeparationJob failure must be a no-op");
    }
    // R16：状态携带请求代次与稳定身份——每次 start 递增，同一请求身份稳定，切换模型/输入后不匹配。
    {
        const auto snap = job.snapshot();
        require(snap.generation == 2, "SeparationJob generation must increment per accepted start");
        require(!snap.input_set.empty() && !snap.model_identity.empty() && !snap.source.empty(),
                "SeparationJob status must carry input/model/source identity");
        voc::SeparationRequest request;
        request.input = path_text(root / "missing.wav");
        request.primary = path_text(root / "vocals.wav");
        request.secondary = path_text(root / "instrumental.wav");
        request.weights = path_text(root / "missing.weights.ckpt");
        request.models = path_text(root / "models");
        auto identity = voc::separation_task_identity(request);
        require(identity.input_key == snap.input_set && identity.model_key == snap.model_identity,
                "same request must produce the same identity as the snapshot");
        identity.generation = snap.generation;
        require(voc::separation_status_matches(snap, identity), "same request identity must match the status");
        auto other = request;
        other.weights = path_text(root / "other.weights.ckpt");
        auto other_identity = voc::separation_task_identity(other);
        other_identity.generation = snap.generation;
        require(!voc::separation_status_matches(snap, other_identity),
                "different model identity must not match the status");
        // 输入集合身份与顺序无关、大小写折叠（Windows），同一集合不同写法必须相等。
        auto multi_a = request;
        multi_a.inputs = {path_text(root / "b.wav"), path_text(root / "a.wav")};
        auto multi_b = request;
        multi_b.inputs = {path_text(root / "A.WAV"), path_text(root / "B.WAV")};
        require(voc::separation_task_identity(multi_a).input_key == voc::separation_task_identity(multi_b).input_key,
                "input set identity must be order-insensitive and case-folded");
        auto shifts = voc::separation_task_identity(request);
        require(shifts.model_key != voc::separation_task_identity(other).model_key,
                "model identity must distinguish different weights");
        require(!snap.source.empty(), "source label must not be empty");
    }
    {
        voc::SeparationJob scoped;
        voc::SeparationRequest request;
        request.input = path_text(root / "missing.wav");
        request.primary = path_text(root / "vocals.wav");
        request.secondary = path_text(root / "instrumental.wav");
        request.weights = path_text(root / "missing.weights.ckpt");
        scoped.start(std::move(request));
    }
    std::println("[ok] SeparationJob validation/failure snapshot/message and repeated start semantics");
}

void check_enhancement_device_policy() {
    using namespace voc::inference;
    // R10：模型族按权重扩展名判定（大小写不敏感）。
    require(enhancement_model_family("a.onnx", true) == EnhancementModelFamily::UvrFoxJoy, "onnx should be FoxJoy");
    require(enhancement_model_family("A.ONNX", true) == EnhancementModelFamily::UvrFoxJoy,
            "uppercase onnx should be FoxJoy");
    require(enhancement_model_family("r.ckpt", true) == EnhancementModelFamily::UvrRoformer,
            "ckpt should be Roformer");
    require(enhancement_model_family("v.pth", true) == EnhancementModelFamily::UvrVr, "pth should be VR/HP2");
    require(enhancement_model_family("x.bin", false) == EnhancementModelFamily::Frcrn, "denoise should be FRCRN");

    // 自动模式解析为具体设备（不再把 auto 传给模型），显式请求只有一个候选。
    const auto vr_auto = plan_enhancement_devices(EnhancementModelFamily::UvrVr, "auto");
    require(vr_auto.automatic && vr_auto.error.empty(), "VR auto plan must be automatic without error");
    require(vr_auto.candidates == std::vector<std::string>({"cuda", "cpu"}),
            "VR auto should try CUDA then CPU");
    const auto vr_cpu = plan_enhancement_devices(EnhancementModelFamily::UvrVr, "cpu");
    require(!vr_cpu.automatic && vr_cpu.candidates == std::vector<std::string>({"cpu"}),
            "explicit cpu must be the only candidate");
    const auto foxjoy_auto = plan_enhancement_devices(EnhancementModelFamily::UvrFoxJoy, "auto");
    require(foxjoy_auto.candidates == std::vector<std::string>({"dml", "cpu"}),
            "FoxJoy auto should prefer DirectML then CPU");
    const auto directml_alias = plan_enhancement_devices(EnhancementModelFamily::UvrFoxJoy, "DirectML");
    require(!directml_alias.automatic && directml_alias.candidates == std::vector<std::string>({"dml"}),
            "DirectML alias should normalize to dml");
    const auto frcrn_auto = plan_enhancement_devices(EnhancementModelFamily::Frcrn, "auto");
    require(frcrn_auto.candidates == std::vector<std::string>({"cuda", "cpu"}),
            "FRCRN auto should try CUDA then CPU");
    // 不支持的显式设备是参数错误（FRCRN 无 DML、VR 无 DML、未知值）。
    require(!plan_enhancement_devices(EnhancementModelFamily::Frcrn, "dml").error.empty(),
            "FRCRN must reject dml");
    require(!plan_enhancement_devices(EnhancementModelFamily::UvrVr, "dml").error.empty(),
            "VR/HP2 must reject dml");
    require(!plan_enhancement_devices(EnhancementModelFamily::UvrVr, "gpu").error.empty(),
            "unknown device value must be a parameter error");

    // 自动模式：运行时失败后回退，并回传实际设备与原因（显式模式不回退）。
    {
        std::vector<std::string> tried;
        EnhancementExecution execution;
        const auto result = run_enhancement_with_devices(
            plan_enhancement_devices(EnhancementModelFamily::Frcrn, "auto"), &execution,
            [&](std::string_view device) {
                tried.emplace_back(device);
                if (device == "cuda") throw std::runtime_error("CUDA 当前不可用");
                return gsv::train::AudioBatchResult{.succeeded = 1, .failed = 0, .outputs = 1};
            });
        require(tried == std::vector<std::string>({"cuda", "cpu"}), "auto plan should fall back to cpu");
        require(result.outputs == 1 && !result.cancelled, "fallback run should succeed");
        require(execution.device == "cpu" && execution.automatic && execution.fallback,
                "execution must report the actual device and fallback");
        require(execution.fallback_reason.find("CUDA 当前不可用") != std::string::npos,
                "fallback reason must contain the real device error");
    }
    {
        int attempts = 0;
        bool threw = false;
        try {
            (void)run_enhancement_with_devices(
                plan_enhancement_devices(EnhancementModelFamily::Frcrn, "cuda"), nullptr,
                [&](std::string_view) -> gsv::train::AudioBatchResult {
                    ++attempts;
                    throw std::runtime_error("CUDA 当前不可用");
                });
        } catch (const std::runtime_error&) {
            threw = true;
        }
        require(threw && attempts == 1, "explicit device failure must not fall back");
    }
    {
        int attempts = 0;
        bool threw = false;
        try {
            (void)run_enhancement_with_devices(
                plan_enhancement_devices(EnhancementModelFamily::UvrVr, "auto"), nullptr,
                [&](std::string_view) -> gsv::train::AudioBatchResult {
                    ++attempts;
                    throw std::invalid_argument("--uvr 需要输入、输出目录和权重");
                });
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        require(threw && attempts == 1, "parameter errors must not be retried or masked");
    }
    {
        // 部分成功（已有产物）不换设备重跑，避免同一批文件被重复写出。
        int attempts = 0;
        const auto result = run_enhancement_with_devices(
            plan_enhancement_devices(EnhancementModelFamily::Frcrn, "auto"), nullptr,
            [&](std::string_view) -> gsv::train::AudioBatchResult {
                ++attempts;
                return gsv::train::AudioBatchResult{.succeeded = 1, .failed = 1, .outputs = 1};
            });
        require(attempts == 1 && result.outputs == 1 && result.failed == 1,
                "partial success must not retry the whole batch on another device");
    }
    std::println("[ok] enhancement device policy (R10): family classification, auto plans, fallback rules");
}

void check_cpu_scope_stage_devices() {
    // R20：--cpu 是全流程约束，必须覆盖能量/ASR/VAD/CTC 全部阶段。
    voc::vocsp::Options options;
    options.use_cuda = true;
    options.asr_gpu = true;
    auto stages = voc::vocsp::stage_devices(options);
    require(stages.energy_gpu && stages.asr_gpu && stages.vad_gpu && stages.ctc_gpu,
            "default options should keep per-stage GPU preferences");
    options.cpu_only = true;
    stages = voc::vocsp::stage_devices(options);
    require(!stages.energy_gpu && !stages.asr_gpu && !stages.vad_gpu && !stages.ctc_gpu,
            "--cpu must disable every GPU stage");
    voc::vocsp::Options cpu_defaults;
    cpu_defaults.use_cuda = false;
    cpu_defaults.asr_gpu = false;
    stages = voc::vocsp::stage_devices(cpu_defaults);
    require(!stages.energy_gpu && !stages.asr_gpu && stages.vad_gpu && stages.ctc_gpu,
            "explicit cpu flags should not change VAD/CTC defaults");
    std::println("[ok] --cpu stage scope (R20): energy/ASR/VAD/CTC all respect cpu_only");
}

void check_analysis_generation_rule() {
    // R18：后台准备/分析结果只在代次相等时应用；过期结果直接丢弃。
    using voc::slice_analysis::accept_analysis_generation;
    require(!accept_analysis_generation(0, 0), "zero generations must not apply");
    require(accept_analysis_generation(3, 3), "matching generation must apply");
    require(!accept_analysis_generation(4, 3), "older generation must be discarded");
    require(!accept_analysis_generation(0, 1), "unknown active generation must not apply");
    std::println("[ok] analysis generation rule (R18): stale background results are discarded");
}

void check_gsv_runner_slots() {
    gsv::Runner runner;
    require(!runner.running() && !runner.loading() && !runner.busy(), "new gsv::Runner must be idle");
    require(runner.drain().empty(), "new gsv::Runner must have no events");
    require(!runner.result().ok, "new gsv::Runner result must be empty");
    require(!runner.loaded() && !runner.reference_ready(), "new gsv::Runner must be unloaded");
    runner.cancel();
    require(!runner.busy(), "idle cancel must not mark gsv::Runner busy");
    runner.reset();
    require(!runner.busy(), "idle reset must leave gsv::Runner idle");

    // Empty model directory: Engine::load fails fast with a Status error; the runner
    // queues log/stage/Finished events and clears busy/loading when the Job settles.
    for (int round = 0; round < 2; ++round) {
        gsv::Request request;
        require(runner.load(request), "gsv::Runner load should accept a queued request");
        require(wait_until([&] { return !runner.busy(); }), "gsv::Runner load did not settle");
        require(!runner.running() && !runner.loading(), "gsv::Runner flags wrong after load failure");
        const auto result = runner.result();
        require(!result.ok && !result.error.empty(), "empty load must fail and keep error text");
        require(!runner.loaded(), "failed load must not mark the runner loaded");
        const auto events = runner.drain();
        bool finished = false;
        bool error_log = false;
        bool failed_stage = false;
        for (const auto& event : events) {
            if (event.kind == gsv::Event::Kind::Finished) {
                finished = !event.ok && !event.text.empty();
            }
            if (event.kind == gsv::Event::Kind::Log && event.level == gsv::Level::Error) error_log = true;
            if (event.kind == gsv::Event::Kind::Stage && event.stage == gsv::Stage::Failed) failed_stage = true;
        }
        require(finished && error_log && failed_stage, "failed load events missing");
        require(runner.drain().empty(), "gsv::Runner drain must consume events");
    }

    // prepare_reference and each generate entry point fail fast on the unloaded engine;
    // all of them share the same Job slot and publish a Finished event + result.
    for (int kind = 0; kind < 4; ++kind) {
        gsv::Request request;
        request.ref_wav = "missing-ref.wav";
        request.ref_text = "reference";
        request.text = "text";
        bool accepted = false;
        if (kind == 0) accepted = runner.prepare_reference(request);
        else if (kind == 1) accepted = runner.start(request);
        else if (kind == 2) accepted = runner.start_stream(request);
        else accepted = runner.start_fragment(request, false);
        require(accepted, "gsv::Runner slot should accept the queued operation");
        require(wait_until([&] { return !runner.busy(); }), "gsv::Runner operation did not settle");
        require(!runner.running() && !runner.loading(), "gsv::Runner flags wrong after operation failure");
        const auto result = runner.result();
        require(!result.ok && !result.error.empty(), "operation on unloaded engine should fail with an error");
        const auto events = runner.drain();
        bool finished = false;
        for (const auto& event : events) {
            if (event.kind == gsv::Event::Kind::Finished) finished = !event.ok && !event.text.empty();
        }
        require(finished, "operation failure Finished event missing");
    }

    runner.reset();
    require(!runner.busy() && !runner.loaded(), "reset should leave gsv::Runner idle and unloaded");
    {
        gsv::Runner scoped;
        gsv::Request request;
        request.ref_wav = "missing-ref.wav";
        request.ref_text = "reference";
        (void)scoped.start_stream(request);
    }
    std::println("[ok] gsv::Runner load/prepare/generate/fragment failures on the shared Job slot");
}

} // namespace

int main(int argc, char** argv) {
    try {
        // 可选真实特征构建。仅供带本地权重的小样本验证，普通 CTest 不读取模型。
        if (argc == 6 && std::string_view(argv[1]) == "--prepare-gsv") {
            gsv::train::PrepareDatasetOptions options;
            options.input = argv[2];
            options.output = argv[3];
            options.models = argv[4];
            options.data = argv[5];
            options.n_process = 1;
            require(!std::filesystem::exists(options.output), "use a new dataset directory");
            const auto result = voc::prepare_gsv_dataset(options, {}, [](const auto& event) {
                if (!event.error.empty()) std::println(std::cerr, "{}", event.error);
            });
            std::println("prepared={} failed={} cancelled={}", result.succeeded, result.failed, result.cancelled);
            return result.succeeded && !result.failed && !result.cancelled ? 0 : 1;
        }
        require(argc == 1, "usage: [--prepare-gsv list output models frontend]");
        check_slice_reexport();
        check_training_job_failure_and_restart();
        check_factory_runner_lifecycle();
        check_data_job_failure_paths();
        check_separation_job_failure_and_restart();
        check_enhancement_device_policy();
        check_cpu_scope_stage_devices();
        check_analysis_generation_rule();
        check_gsv_runner_slots();
        std::println("all job runner checks passed");
        return 0;
    } catch (const std::exception& error) {
        std::println(std::cerr, "job runner check failed: {}", error.what());
        return 1;
    } catch (...) {
        std::println(std::cerr, "job runner check failed: unknown exception");
        return 1;
    }
}
