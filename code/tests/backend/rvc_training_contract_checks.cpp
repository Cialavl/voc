import std;
import voc.training.conversion.rvc;
import voc.training.conversion.rvc.backend;

// CLI contract checks for the RVC training slice C boundary:
//   * business facade (voc_rvc_training_session) only dispatches through the
//     installed RvcTrainingBackend port and fails with a clear composition-root
//     diagnostic without one;
//   * the backend receives the original request, stop token and event sink;
//     outcome fields/events pass through unchanged;
//   * backend exceptions are converted to the legacy "训练异常：" failure outcome
//     (the public run_rvc_training entry never lets them escape);
//   * pure business rules rvc_prepared_manifest/rvc_speaker_source_path keep
//     their behavior and the public header still re-exports rvc.train types.

namespace {
using namespace voc;

void require(bool ok, std::string_view message) {
    if (!ok) throw std::runtime_error(std::string(message));
}

bool contains(std::string_view text, std::string_view needle) { return text.find(needle) != std::string_view::npos; }

struct TempDirectory {
    explicit TempDirectory(std::string_view tag) {
        static std::atomic<unsigned> counter{0};
        path = std::filesystem::temp_directory_path() /
               (std::string("mkvoc-rvc-training-") + std::string(tag) + "-" +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + "-" +
                std::to_string(++counter));
        std::filesystem::create_directories(path);
    }
    ~TempDirectory() {
        std::error_code ignored;
        std::filesystem::remove_all(path, ignored);
    }
    TempDirectory(const TempDirectory&) = delete;
    TempDirectory& operator=(const TempDirectory&) = delete;
    std::filesystem::path path;
};

void write_file(const std::filesystem::path& path, std::string_view bytes) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    require(static_cast<bool>(out), "write test file");
}

struct FakeBackend final : RvcTrainingBackend {
    RvcTrainOutcome run_training(const RvcTrainOptions& options, std::stop_token stop,
                                 const RvcTrainingEvents& events) override {
        ++calls;
        seen_options = options;
        seen_stop = stop;
        seen_events = events;
        if (throw_std) throw std::runtime_error("fake backend failure");
        if (throw_other) throw 42;
        if (emit_events) {
            if (events.log) events.log("fake log", 3);
            if (events.progress) events.progress(RvcTrainProgress{"fake stage", 0.5F, 2, 3});
            if (events.diagnostic) events.diagnostic(RvcTrainLossPoint{7, 0.25F, 0.125F}, nullptr);
        }
        return result;
    }

    int calls = 0;
    bool throw_std = false;
    bool throw_other = false;
    bool emit_events = false;
    RvcTrainOptions seen_options;
    std::stop_token seen_stop;
    RvcTrainingEvents seen_events;
    RvcTrainOutcome result;
};

void check_missing_backend_diagnostic() {
    uninstall_rvc_training_backend();
    require(!rvc_training_backend(), "registry must be empty before installation");
    bool require_threw = false;
    try {
        (void)require_rvc_training_backend();
    } catch (const std::runtime_error& error) {
        require_threw = contains(error.what(), "尚未安装") && contains(error.what(), "voc_rvc_training_backend");
    }
    require(require_threw, "require_rvc_training_backend must explain the missing backend and composition root");

    RvcTrainOptions options;
    options.stage = RvcTrainStage::Index;
    options.media_path = "media.wav";
    const auto outcome = run_rvc_training(options, {}, {});
    require(!outcome.ok && !outcome.cancelled, "missing backend must return a non-cancelled failure outcome");
    require(outcome.stage == RvcTrainStage::Index, "failure outcome must preserve the requested stage");
    require(contains(outcome.error, "训练异常：") && contains(outcome.error, "尚未安装") &&
                contains(outcome.error, "voc_rvc_training_backend"),
            "run_rvc_training without a backend must return the composition-root diagnostic without throwing");
    require(outcome.model_path.empty() && outcome.index_path.empty() && outcome.dataset_manifest.empty(),
            "missing backend must not fabricate result paths");
    require(outcome.speaker_count == 1 && outcome.segments == 0, "missing backend must keep outcome defaults");
}

void check_facade_dispatch() {
    uninstall_rvc_training_backend();
    auto fake = std::make_shared<FakeBackend>();
    install_rvc_training_backend(fake);
    require(rvc_training_backend() == fake, "installed backend is visible through the registry");

    RvcTrainOptions options;
    options.media_path = "media.wav";
    options.dataset_dir = "dataset-dir";
    options.assets_root = "assets-root";
    options.base_model = "base.pth";
    options.discriminator_base = "disc.pth";
    options.output_model = "out/model.pth";
    options.epochs = 7;
    options.batch_size = 3;
    options.learning_rate = 2.5e-4F;
    options.max_segments = 44;
    options.min_seconds = 1.5;
    options.max_seconds = 8.5;
    options.max_minutes = 4;
    options.use_cuda = false;
    options.all_cuda_devices = true;
    options.f0_method = "pm";
    options.save_every_epoch = 9;
    options.save_latest = true;
    options.save_weights = true;
    options.amp_init_scale = 1024.0F;
    options.amp_mode = 2;
    options.n_process = 5;
    options.feature_devices = "cuda:0,dml:1";
    options.pitch_devices = "cpu";
    options.dataset_mode = 2;
    options.single_speaker_id = 6;
    options.use_gan = false;
    options.build_index = false;
    options.index_nlist = 42;
    options.hf_teacher = true;
    options.hf_weight = 1.5F;
    options.official_slicer = false;
    options.index_skip_if_exists = false;
    options.index_reuse_trained = false;
    options.index_precluster_threshold = 123;
    options.index_precluster_clusters = 45;
    options.index_precluster_max_iter = 12;
    options.index_precluster_tolerance = 2e-4;
    options.index_save_total_features = false;
    options.outside_index_root = "outside";
    options.index_legacy_alias = false;
    options.checkpoint_dir = "ckpt-dir";
    options.resume = false;
    options.grad_clip = 0.0;
    options.use_amp = true;
    options.cache_data_on_device = true;
    options.cache_data_max_mb = 512;
    options.stage = RvcTrainStage::Model;

    fake->emit_events = true;
    fake->result.ok = true;
    fake->result.cancelled = false;
    fake->result.error = "fake-error";
    fake->result.model_path = "out/model_e3_s10.pth";
    fake->result.index_path = "out/added.index";
    fake->result.dataset_manifest = "dataset-dir/dataset/manifest.json";
    fake->result.checkpoint_dir = "out/ckpt";
    fake->result.segments = 12;
    fake->result.speaker_count = 2;
    fake->result.seconds = 1.25;
    fake->result.stage = RvcTrainStage::Model;
    fake->result.device = "cuda";

    std::stop_source stop;
    std::vector<std::string> logs;
    std::vector<int> log_levels;
    std::vector<RvcTrainProgress> progresses;
    std::vector<RvcTrainLossPoint> diagnostics;
    const RvcTrainingEvents events{
        .log = [&](const std::string& line, int level) {
            logs.push_back(line);
            log_levels.push_back(level);
        },
        .progress = [&](const RvcTrainProgress& progress) { progresses.push_back(progress); },
        .diagnostic = [&](const RvcTrainLossPoint& point, std::shared_ptr<const rvc::train::TrainMelPreview>) {
            diagnostics.push_back(point);
        },
    };
    const auto returned = run_rvc_training(options, stop.get_token(), events);
    require(fake->calls == 1, "facade must call the installed backend once");
    const auto& seen = fake->seen_options;
    require(seen.media_path == "media.wav" && seen.dataset_dir == "dataset-dir" && seen.assets_root == "assets-root" &&
                seen.base_model == "base.pth" && seen.discriminator_base == "disc.pth" &&
                seen.output_model == "out/model.pth",
            "path options must pass through unchanged");
    require(seen.epochs == 7 && seen.batch_size == 3 && seen.learning_rate == 2.5e-4F && seen.max_segments == 44 &&
                seen.min_seconds == 1.5 && seen.max_seconds == 8.5 && seen.max_minutes == 4,
            "dataset/training numeric options must pass through unchanged");
    require(!seen.use_cuda && seen.all_cuda_devices && seen.f0_method == "pm" && seen.save_every_epoch == 9 &&
                seen.save_latest && seen.save_weights && seen.amp_init_scale == 1024.0F && seen.amp_mode == 2 &&
                seen.n_process == 5 && seen.feature_devices == "cuda:0,dml:1" && seen.pitch_devices == "cpu" &&
                seen.dataset_mode == 2 && seen.single_speaker_id == 6,
            "device/feature options must pass through unchanged");
    require(!seen.use_gan && !seen.build_index && seen.index_nlist == 42 && seen.hf_teacher && seen.hf_weight == 1.5F &&
                !seen.official_slicer && !seen.index_skip_if_exists && !seen.index_reuse_trained &&
                seen.index_precluster_threshold == 123 && seen.index_precluster_clusters == 45 &&
                seen.index_precluster_max_iter == 12 && seen.index_precluster_tolerance == 2e-4 &&
                !seen.index_save_total_features && seen.outside_index_root == "outside" && !seen.index_legacy_alias,
            "index/teacher options must pass through unchanged");
    require(seen.checkpoint_dir == "ckpt-dir" && !seen.resume && seen.grad_clip == 0.0 && seen.use_amp &&
                seen.cache_data_on_device && seen.cache_data_max_mb == 512 && seen.stage == RvcTrainStage::Model,
            "checkpoint/amp/cache/stage options must pass through unchanged");
    require(fake->seen_stop.stop_possible() && !fake->seen_stop.stop_requested(), "stop token must pass through");
    stop.request_stop();
    require(fake->seen_stop.stop_requested(), "backend stop token must observe the caller's stop request");
    require(static_cast<bool>(fake->seen_events.log) && static_cast<bool>(fake->seen_events.progress) &&
                static_cast<bool>(fake->seen_events.diagnostic),
            "event callbacks must pass through");
    require(logs.size() == 1 && logs[0] == "fake log" && log_levels[0] == 3, "log callback must pass through");
    require(progresses.size() == 1 && progresses[0].stage == "fake stage" && progresses[0].fraction == 0.5F &&
                progresses[0].epoch == 2 && progresses[0].epochs == 3,
            "progress callback must pass through");
    require(diagnostics.size() == 1 && diagnostics[0].step == 7 && diagnostics[0].loss == 0.25F &&
                diagnostics[0].mel_loss == 0.125F,
            "diagnostic callback must pass through");
    require(returned.ok && !returned.cancelled && returned.error == "fake-error" &&
                returned.model_path == "out/model_e3_s10.pth" && returned.index_path == "out/added.index" &&
                returned.dataset_manifest == "dataset-dir/dataset/manifest.json" && returned.checkpoint_dir == "out/ckpt" &&
                returned.segments == 12 && returned.speaker_count == 2 && returned.seconds == 1.25 &&
                returned.stage == RvcTrainStage::Model && returned.device == "cuda",
            "backend outcome must pass through unchanged");

    // Empty event callbacks are valid; a cancelled outcome passes through as-is.
    fake->emit_events = true;
    fake->result = {};
    fake->result.cancelled = true;
    stop.request_stop();
    const auto cancelled = run_rvc_training(options, stop.get_token(), {});
    require(fake->calls == 2 && fake->seen_stop.stop_requested(), "requested stop must reach the backend");
    require(!cancelled.ok && cancelled.cancelled && cancelled.stage == RvcTrainStage::All,
            "cancelled backend outcome must pass through");

    // Exceptions escaping the backend are converted into the legacy failure outcome.
    fake->emit_events = false;
    fake->throw_std = true;
    fake->result = {};
    const auto failed = run_rvc_training(options, {}, {});
    require(fake->calls == 3, "throwing backend was still invoked");
    require(!failed.ok && !failed.cancelled, "backend exception must become a non-cancelled failure outcome");
    require(failed.stage == options.stage, "exception failure must preserve requested stage");
    require(contains(failed.error, "训练异常：") && contains(failed.error, "fake backend failure"),
            "std::exception must map to legacy 训练异常 failure text");
    require(failed.seconds >= 0.0, "exception failure must carry elapsed seconds");
    require(failed.model_path.empty() && failed.index_path.empty(), "exception failure must not fabricate paths");

    fake->throw_std = false;
    fake->throw_other = true;
    const auto unknown = run_rvc_training(options, {}, {});
    require(fake->calls == 4 && !unknown.ok && !unknown.cancelled && unknown.stage == options.stage,
            "unknown exception must become a non-cancelled failure outcome");
    require(contains(unknown.error, "训练异常：未知错误"), "unknown exception must map to legacy diagnostic");

    fake->throw_other = false;
    auto replacement = std::make_shared<FakeBackend>();
    install_rvc_training_backend(replacement);
    require(rvc_training_backend() == replacement, "install_rvc_training_backend replaces the current backend");
    (void)run_rvc_training(options, {}, {});
    require(replacement->calls == 1 && fake->calls == 4, "calls go to the replacement backend");
}

void check_uninstall_and_registry_clearing() {
    auto fake = std::make_shared<FakeBackend>();
    install_rvc_training_backend(fake);
    require(rvc_training_backend() == fake, "backend installed before uninstall");
    uninstall_rvc_training_backend();
    require(!rvc_training_backend(), "uninstall clears the backend");
    const auto outcome = run_rvc_training({}, {}, {});
    require(!outcome.ok && contains(outcome.error, "尚未安装"),
            "uninstalled backend is rejected with a clear failure outcome");

    install_rvc_training_backend(std::make_shared<FakeBackend>());
    require(static_cast<bool>(rvc_training_backend()), "backend can be re-installed after uninstall");
    install_rvc_training_backend(nullptr);
    require(!rvc_training_backend(), "installing nullptr clears the backend");
    bool threw = false;
    try {
        (void)require_rvc_training_backend();
    } catch (const std::runtime_error& error) {
        threw = contains(error.what(), "尚未安装");
    }
    require(threw, "installing nullptr restores the missing-backend diagnostic");
    uninstall_rvc_training_backend();
}

void set_time(const std::filesystem::path& path, std::filesystem::file_time_type value) {
    std::error_code error;
    std::filesystem::last_write_time(path, value, error);
    require(!error, "set fixture file time");
}

void check_pure_rules() {
    TempDirectory temp("rules");
    const auto root = temp.path.string();
    const auto staged = temp.path / "dataset" / "manifest.json";
    const auto one_click = temp.path / "manifest.json";
    const auto preprocessed = temp.path / "preprocessed" / "manifest.json";
    const auto manifest_of = [&](std::string_view text) { return std::filesystem::path(std::string(text)); };

    require(manifest_of(rvc_speaker_source_path(root)) == temp.path / "multispeaker_source.json",
            "speaker source path must join multispeaker_source.json");
    require(rvc_prepared_manifest(root) == one_click.string() || manifest_of(rvc_prepared_manifest(root)) == one_click,
            "missing manifests fall back to the one-click manifest path");

    write_file(staged, "staged");
    require(manifest_of(rvc_prepared_manifest(root)) == staged, "only staged manifest present must select staged");

    write_file(one_click, "one-click");
    const auto base_time = std::filesystem::file_time_type::clock::now();
    set_time(staged, base_time + std::chrono::hours(2));
    set_time(one_click, base_time);
    require(manifest_of(rvc_prepared_manifest(root)) == staged, "newer staged manifest must win over one-click");

    set_time(staged, base_time);
    set_time(one_click, base_time + std::chrono::hours(2));
    require(manifest_of(rvc_prepared_manifest(root)) == one_click, "newer one-click manifest must win over staged");

    write_file(preprocessed, "preprocessed");
    set_time(staged, base_time);
    set_time(one_click, base_time + std::chrono::hours(1));
    set_time(preprocessed, base_time + std::chrono::hours(2));
    require(manifest_of(rvc_prepared_manifest(root)) == staged,
            "newer preprocessed manifest must count as staged freshness");

    set_time(one_click, base_time + std::chrono::hours(3));
    require(manifest_of(rvc_prepared_manifest(root)) == one_click,
            "one-click must win when newer than both staged and preprocessed manifests");

    // Even without dataset/manifest.json, a fresh preprocessed manifest resolves to the staged path.
    std::error_code ignored;
    std::filesystem::remove(staged, ignored);
    set_time(one_click, base_time);
    set_time(preprocessed, base_time + std::chrono::hours(2));
    require(manifest_of(rvc_prepared_manifest(root)) == staged,
            "preprocessed manifest alone must select the staged manifest path");

    // Public header source compatibility: rvc.train DTOs stay re-exported and diagnostics keep their shape.
    static_assert(std::is_enum_v<RvcTrainStage>);
    static_assert(std::is_default_constructible_v<RvcTrainOptions>);
    require(rvc::train::kOfficialSpkEmbedDim == 110, "rvc.train must remain re-exported from the public header");
    RvcTrainDiagnostics diagnostics;
    diagnostics.points.push_back(RvcTrainLossPoint{3, 0.5F, 0.25F});
    diagnostics.points.push_back(RvcTrainLossPoint{4, 0.375F, 0.125F});
    while (diagnostics.points.size() > kRvcLossHistory) diagnostics.points.pop_front();
    require(diagnostics.points.size() == 2 && diagnostics.points.back().step == 4 && !diagnostics.mel,
            "diagnostics must keep deque/shared_ptr preview shape");
    RvcTrainingEvents events;
    events.diagnostic = [](const RvcTrainLossPoint& point, std::shared_ptr<const rvc::train::TrainMelPreview> preview) {
        require(point.step == 9 && !preview, "diagnostic callback keeps TrainMelPreview shared_ptr parameter");
    };
    events.diagnostic(RvcTrainLossPoint{9, 0.1F, 0.2F}, nullptr);
}

// ============================================================================
// R11/R07/R13/R22：清单身份、终态/更新计数/设备映射、取消监视线程
// ============================================================================

void check_manifest_identity() {
    TempDirectory temp("manifest");
    const auto manifest = temp.path / "dataset" / "manifest.json";
    write_file(manifest, "{\"segments\":1}");
    const std::string manifest_text = manifest.string();
    const RvcManifestIdentity captured = rvc_capture_manifest_identity(manifest_text);
    require(captured.valid() && captured.path == manifest_text, "manifest identity captures path");
    require(captured.modified == std::filesystem::last_write_time(manifest),
            "manifest identity captures real mtime");
    require(rvc_manifest_identity_matches(captured, manifest_text), "same path and mtime must match");
    // 清单被替换（mtime 改变）→ 拒绝复用上次模型/诊断。
    set_time(manifest, captured.modified + std::chrono::hours(1));
    require(!rvc_manifest_identity_matches(captured, manifest_text),
            "replaced manifest (new mtime) must invalidate model association");
    // 记录的身份为空（旧状态/GPU 路径未回传）→ 永不匹配。
    RvcManifestIdentity missing_time;
    missing_time.path = manifest_text;
    require(!missing_time.valid() && !rvc_manifest_identity_matches(missing_time, manifest_text),
            "identity without real mtime must not match");
    // 另一份清单路径（即使存在且时间相同）→ 路径不同不匹配。
    const auto other = temp.path / "manifest.json";
    write_file(other, "other");
    set_time(other, captured.modified);
    require(!rvc_manifest_identity_matches(captured, other.string()), "different manifest path must not match");
    // 不存在的清单：捕获为 invalid，不匹配。
    const auto absent = temp.path / "absent.json";
    require(!rvc_capture_manifest_identity(absent.string()).valid(), "absent manifest has no identity");
    require(!rvc_manifest_identity_matches(captured, absent.string()), "absent manifest cannot match");
}

void check_outcome_mapping() {
    // R11：GPU 结果 → 业务结果保留清单路径；宿主在可信提交后捕获真实 mtime 形成身份。
    TempDirectory temp("outcome");
    const auto manifest = temp.path / "manifest.json";
    write_file(manifest, "manifest");
    const auto manifest_time = std::filesystem::file_time_type::clock::now() - std::chrono::hours(3);
    set_time(manifest, manifest_time);

    RvcTrainGpuOutcome gpu;
    gpu.status = 1;
    gpu.used_cuda = true;
    gpu.device_index = 0;
    gpu.device = "cuda:0";
    gpu.deliverable = true;
    gpu.effective_updates = 12;
    gpu.skipped_updates = 1;
    gpu.pending_gradients = 0;
    gpu.model_path = "out/model.pth";
    gpu.index_path = "out/model.index";
    gpu.dataset_manifest = manifest.string();
    gpu.checkpoint_dir = "out/ckpt";
    gpu.segments = 9;
    gpu.speaker_count = 2;
    gpu.seconds = 4.5;
    gpu.stage = RvcTrainStage::All;
    const RvcTrainOutcome outcome = map_rvc_train_outcome(gpu);
    require(outcome.ok && !outcome.cancelled && outcome.deliverable && !outcome.no_effective_update &&
                outcome.terminal == RvcTrainTerminal::Completed && !outcome.cancel_requested,
            "successful GPU outcome maps to completed/deliverable");
    require(outcome.model_path == "out/model.pth" && outcome.index_path == "out/model.index" &&
                outcome.dataset_manifest == manifest.string() && outcome.checkpoint_dir == "out/ckpt" &&
                outcome.segments == 9 && outcome.speaker_count == 2 && outcome.seconds == 4.5,
            "GPU outcome paths and counters must survive mapping");
    require(outcome.device == "cuda:0" && outcome.device_index == 0 && outcome.effective_updates == 12 &&
                outcome.skipped_updates == 1 && outcome.pending_gradients == 0 &&
                outcome.stage == RvcTrainStage::All,
            "GPU outcome device/update counters must survive mapping");
    // 清单未变可保留模型关联，清单被替换则失效。
    const RvcManifestIdentity recorded = rvc_capture_manifest_identity(outcome.dataset_manifest);
    require(recorded.valid() && recorded.modified == manifest_time,
            "host captures real manifest mtime after trusted commit");
    require(rvc_manifest_identity_matches(recorded, manifest.string()),
            "unchanged manifest keeps model association");
    set_time(manifest, manifest_time + std::chrono::minutes(5));
    require(!rvc_manifest_identity_matches(recorded, manifest.string()),
            "replaced manifest invalidates model association");

    // R13：从 CUDA 回退 CPU 的结构化结果：设备为 cpu、卡号 -1、回退原因保留。
    RvcTrainGpuOutcome fallback;
    fallback.status = 1;
    fallback.used_cuda = false;
    fallback.device_index = 0;   // 即使插件填了 0，未实际用 CUDA 也归为 -1
    fallback.device = "cpu";
    fallback.fallback_reason = "CUDA 不可用，已回退 CPU";
    fallback.deliverable = true;
    fallback.model_path = "out/cpu.pth";
    fallback.stage = RvcTrainStage::Model;
    const RvcTrainOutcome fallback_outcome = map_rvc_train_outcome(fallback);
    require(fallback_outcome.ok && fallback_outcome.device == "cpu" && fallback_outcome.device_index == -1 &&
                fallback_outcome.device_fallback_reason == "CUDA 不可用，已回退 CPU" &&
                fallback_outcome.model_path == "out/cpu.pth" && fallback_outcome.stage == RvcTrainStage::Model,
            "CUDA->CPU fallback keeps structured reason and reports CPU device");

    // R07：零有效更新 → 非交付失败结果，保留计数与诊断断点，不保留模型路径。
    RvcTrainGpuOutcome zero;
    zero.status = 0;
    zero.used_cuda = true;
    zero.device = "cuda:0";
    zero.device_index = 0;
    zero.effective_updates = 0;
    zero.skipped_updates = 5;
    zero.pending_gradients = 0;
    zero.no_effective_update = true;
    zero.deliverable = false;
    zero.checkpoint_dir = "out/ckpt";
    zero.model_path = "out/should-not-publish.pth";
    zero.error = "本次训练没有任何有效参数更新：未发布可交付推理模型";
    zero.stage = RvcTrainStage::Model;
    const RvcTrainOutcome zero_outcome = map_rvc_train_outcome(zero);
    require(!zero_outcome.ok && !zero_outcome.cancelled && zero_outcome.no_effective_update &&
                !zero_outcome.deliverable && zero_outcome.terminal == RvcTrainTerminal::NoEffectiveUpdate,
            "zero-effective-update result is a non-deliverable NoEffectiveUpdate outcome");
    require(zero_outcome.effective_updates == 0 && zero_outcome.skipped_updates == 5 &&
                zero_outcome.checkpoint_dir == "out/ckpt" && zero_outcome.model_path.empty() &&
                zero_outcome.error.find("有效参数更新") != std::string::npos,
            "zero-update outcome keeps counters/diagnostic checkpoint and hides model path");
    require(!rvc_training_is_deliverable(0) && rvc_training_is_deliverable(1),
            "deliverable requires at least one effective update");
}

void check_terminal_and_cancel_mapping() {
    // R22：区分“已请求取消”“已停止”“已完成提交”“零有效更新”“失败”。
    require(classify_rvc_train_terminal(true, false, false, false) == RvcTrainTerminal::Completed,
            "completed terminal");
    require(classify_rvc_train_terminal(true, false, false, true) == RvcTrainTerminal::CompletedAfterCancelRequest,
            "cancel requested but committed before interruption");
    require(classify_rvc_train_terminal(false, true, false, true) == RvcTrainTerminal::Stopped, "stopped terminal");
    require(classify_rvc_train_terminal(false, false, true, false) == RvcTrainTerminal::NoEffectiveUpdate,
            "zero effective updates terminal");
    require(classify_rvc_train_terminal(false, false, false, false) == RvcTrainTerminal::Failed, "failed terminal");
    require(classify_rvc_train_terminal(false, true, true, true) == RvcTrainTerminal::Stopped,
            "cancelled/stopped wins over zero-update flag");
    require(rvc_train_terminal_name(RvcTrainTerminal::CompletedAfterCancelRequest) == "completed-after-cancel-request" &&
                rvc_train_terminal_name(RvcTrainTerminal::NoEffectiveUpdate) == "no-effective-update" &&
                rvc_train_terminal_name(RvcTrainTerminal::Stopped) == "stopped",
            "terminal names remain observable");

    RvcTrainGpuOutcome cancelled;
    cancelled.status = 2;
    cancelled.cancel_requested = true;
    cancelled.used_cuda = true;
    cancelled.device = "cuda:0";
    cancelled.device_index = 0;
    cancelled.model_path = "out/partial.pth";
    const RvcTrainOutcome stopped = map_rvc_train_outcome(cancelled);
    require(!stopped.ok && stopped.cancelled && stopped.cancel_requested && !stopped.deliverable &&
                stopped.terminal == RvcTrainTerminal::Stopped && stopped.model_path.empty() &&
                stopped.error == "已取消",
            "stopped result maps to cancelled/non-deliverable outcome");

    RvcTrainGpuOutcome committed_after_cancel;
    committed_after_cancel.status = 1;
    committed_after_cancel.cancel_requested = true;
    committed_after_cancel.deliverable = true;
    committed_after_cancel.device = "cuda:0";
    committed_after_cancel.used_cuda = true;
    committed_after_cancel.model_path = "out/done.pth";
    const RvcTrainOutcome committed = map_rvc_train_outcome(committed_after_cancel);
    require(committed.ok && committed.deliverable && committed.cancel_requested &&
                committed.terminal == RvcTrainTerminal::CompletedAfterCancelRequest &&
                committed.model_path == "out/done.pth",
            "completed submission after cancel request stays deliverable and observable");

    RvcTrainGpuOutcome failed;
    failed.status = 0;
    failed.error = "D 检查点与 G 不匹配";
    const RvcTrainOutcome failed_outcome = map_rvc_train_outcome(failed);
    require(!failed_outcome.ok && !failed_outcome.cancelled && failed_outcome.terminal == RvcTrainTerminal::Failed &&
                failed_outcome.error == "D 检查点与 G 不匹配",
            "failed result keeps explicit error");
}

void check_device_probe_rules() {
    // R13：入口存在 ≠ 可用设备；缺插件 / 版本握手失败 / 缺导出 / 无 CUDA 设备 / 可用 分层可辨。
    RvcTrainDeviceProbe probe;
    probe.disabled = true;
    require(classify_rvc_train_device(probe) == RvcTrainDeviceState::Disabled, "disabled plugin state");
    probe = {};
    require(classify_rvc_train_device(probe) == RvcTrainDeviceState::PluginMissing, "missing plugin state");
    auto devices = describe_rvc_train_devices(probe, "module-load-failed");
    require(devices.state == RvcTrainDeviceState::PluginMissing && !devices.cuda_available &&
                devices.cuda_device_count == 0 && devices.reason.find("插件") != std::string::npos &&
                devices.reason.find("module-load-failed") != std::string::npos,
            "missing plugin reason carries loader detail");
    probe.plugin_present = true;
    require(classify_rvc_train_device(probe) == RvcTrainDeviceState::ApiMismatch, "handshake/version rejection state");
    devices = describe_rvc_train_devices(probe);
    require(devices.state == RvcTrainDeviceState::ApiMismatch && devices.reason.find("版本不兼容") != std::string::npos,
            "api mismatch explains version incompatibility");
    probe.api_version_ok = true;
    require(classify_rvc_train_device(probe) == RvcTrainDeviceState::MissingExports, "missing exports state");
    probe.exports_ok = true;
    require(classify_rvc_train_device(probe) == RvcTrainDeviceState::NoCudaDevice, "entry present but no CUDA device");
    devices = describe_rvc_train_devices(probe, "驱动不可用");
    require(devices.state == RvcTrainDeviceState::NoCudaDevice && !devices.cuda_available &&
                devices.reason.find("驱动不可用") != std::string::npos,
            "no-CUDA reason carries plugin detail");
    probe.cuda_available = true;
    require(classify_rvc_train_device(probe) == RvcTrainDeviceState::NoCudaDevice, "zero-card probe is not available");
    probe.cuda_device_count = 2;
    require(classify_rvc_train_device(probe) == RvcTrainDeviceState::Available, "two cards available");
    devices = describe_rvc_train_devices(probe);
    require(devices.state == RvcTrainDeviceState::Available && devices.cuda_available &&
                devices.cuda_device_count == 2 && devices.reason.find("2") != std::string::npos,
            "available devices report actual card count");
    require(rvc_train_device_state_name(RvcTrainDeviceState::Available) == "available" &&
                rvc_train_device_state_name(RvcTrainDeviceState::NoCudaDevice) == "no-cuda-device" &&
                rvc_train_device_state_name(RvcTrainDeviceState::ApiMismatch) == "api-mismatch" &&
                rvc_train_device_state_name(RvcTrainDeviceState::MissingExports) == "missing-exports",
            "device state names");
}

void check_cancel_watcher_rules() {
    // R22：独立监视线程把宿主取消回调转发到内部停止源，不依赖日志/进度回调频率；析构汇合不悬挂。
    {
        std::stop_source stop;
        {
            RvcTrainCancelWatcher watcher(stop, [] { return false; }, std::chrono::milliseconds(5));
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            require(!watcher.requested() && !stop.get_token().stop_requested(),
                    "watcher without host cancellation must not stop training");
        }
        require(!stop.get_token().stop_requested(), "watcher destruction must not request stop");
    }
    {
        std::stop_source stop;
        std::atomic<bool> host_cancel{false};
        RvcTrainCancelWatcher watcher(stop, [&] { return host_cancel.load(); }, std::chrono::milliseconds(5));
        require(!watcher.requested(), "watcher starts without cancellation");
        // 模拟“长时间没有进度/日志回调”的计算阶段：宿主单独置位取消，不调用任何回调。
        host_cancel.store(true);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (!stop.get_token().stop_requested() && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        require(stop.get_token().stop_requested() && watcher.requested(),
                "watcher forwards host cancellation to internal stop token");
        watcher.stop_now();
        watcher.stop_now();   // 幂等
        require(watcher.requested(), "requested state stays observable after join");
    }
    {
        std::stop_source stop;
        std::atomic<bool> host_cancel{true};
        RvcTrainCancelWatcher watcher(stop, [&] { return host_cancel.load(); }, std::chrono::milliseconds(60));
        require(watcher.poll_now(), "poll_now observes pending cancellation immediately");
        require(stop.get_token().stop_requested() && watcher.requested(), "poll_now requests internal stop");
        RvcTrainCancelWatcher inert(stop, {});
        require(!inert.poll_now() && !inert.requested(), "watcher without host callback is inert");
    }
}

void check_outcome_extension_passthrough() {
    // 业务门面只透传：新增的 R07/R13/R22 结果字段不得在分派层被丢弃或改写。
    uninstall_rvc_training_backend();
    auto fake = std::make_shared<FakeBackend>();
    install_rvc_training_backend(fake);
    RvcTrainOptions options;
    options.stage = RvcTrainStage::Model;
    fake->result.ok = true;
    fake->result.deliverable = true;
    fake->result.terminal = RvcTrainTerminal::Completed;
    fake->result.device = "cuda:0";
    fake->result.device_index = 0;
    fake->result.effective_updates = 3;
    fake->result.skipped_updates = 2;
    fake->result.pending_gradients = 1;
    fake->result.device_fallback_reason = "reason";
    const auto returned = run_rvc_training(options, {}, {});
    require(returned.ok && returned.deliverable && returned.terminal == RvcTrainTerminal::Completed &&
                returned.device == "cuda:0" && returned.device_index == 0 && returned.effective_updates == 3 &&
                returned.skipped_updates == 2 && returned.pending_gradients == 1 && !returned.no_effective_update &&
                returned.device_fallback_reason == "reason",
            "business facade must pass through R07/R13/R22 outcome fields unchanged");
    uninstall_rvc_training_backend();
}

} // namespace

int main() {
    try {
        check_missing_backend_diagnostic();
        check_facade_dispatch();
        check_uninstall_and_registry_clearing();
        check_pure_rules();
        check_manifest_identity();
        check_outcome_mapping();
        check_terminal_and_cancel_mapping();
        check_device_probe_rules();
        check_cancel_watcher_rules();
        check_outcome_extension_passthrough();
        std::println("rvc training contract checks: pass");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "rvc training contract checks failed: " << error.what() << '\n';
        return 1;
    }
}
