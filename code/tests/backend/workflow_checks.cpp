import std;
import voc.compute.gsv.synthesis;
import voc.inference.service.rvc;
import voc.foundation.paths;
import voc.workflows.settings.config;
import voc.workflows.synthesis.longcat.plan;
import voc.workflows.synthesis.gsv.plan;
import voc.workflows.conversion.rvc_conversion_plan;
import voc.workflows.conversion.realtime_config;
import voc.workflows.assets.history.result_catalog;

namespace {

namespace fs = std::filesystem;
using namespace std::chrono_literals;
using voc::AppConfig;
using voc::ResultItem;
using voc::RvcOptions;
using voc::path_extension;
using voc::path_join;

void require(bool condition, std::string_view message) {
    if (!condition) throw std::runtime_error(std::string(message));
}

std::string utf8_path(const fs::path& value) {
    const auto text = value.u8string();
    return std::string(reinterpret_cast<const char*>(text.data()), text.size());
}

void write_file(const fs::path& path, std::string_view content = "x") {
    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    require(static_cast<bool>(out), "failed to create fixture file " + utf8_path(path));
    out.write(content.data(), static_cast<std::streamsize>(content.size()));
    require(static_cast<bool>(out), "failed to write fixture file " + utf8_path(path));
}

void set_mtime(const fs::path& path, int offset_seconds) {
    std::error_code error;
    fs::last_write_time(path, fs::file_time_type::clock::now() + std::chrono::seconds(offset_seconds), error);
    require(!error, "failed to set mtime for " + utf8_path(path) + ": " + error.message());
}

struct TempDir {
    fs::path path;
    explicit TempDir(std::string_view tag) {
        path = fs::temp_directory_path() /
            ("voc-workflow-check-" + std::string(tag) + "-" +
             std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        std::error_code error;
        fs::create_directories(path, error);
        require(!error, "failed to create temp dir: " + error.message());
    }
    ~TempDir() {
        std::error_code error;
        fs::remove_all(path, error);
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
};

void check_longcat_progress_and_eta() {
    using namespace voc::workflows::longcat;
    require(phase_active(Phase::Starting) && phase_active(Phase::Loading) && phase_active(Phase::Sampling) &&
                phase_active(Phase::Saving),
            "active phases not reported active");
    require(!phase_active(Phase::Idle) && !phase_active(Phase::Done) && !phase_active(Phase::Failed) &&
                !phase_active(Phase::Cancelled),
            "terminal/idle phases reported active");

    auto near = [](float actual, double expected) {
        return std::abs(static_cast<double>(actual) - expected) <= 1e-6;
    };
    require(near(sampling_progress(0, 0, 0, 10), 0.0), "chunks=0 should give 0");
    require(near(sampling_progress(0, -3, 5, 10), 0.0), "negative chunks should give 0");
    require(near(sampling_progress(1, 4, 0, 10), 0.06), "chunk 1 step 0 should be plan progress");
    require(near(sampling_progress(1, 4, 10, 10), 0.06 + 0.90 * 0.25), "chunk 1 completed wrong");
    require(near(sampling_progress(3, 4, 5, 10), 0.06 + 0.90 * 0.625), "chunk 3 mid-step wrong");
    require(near(sampling_progress(5, 4, 20, 10), 0.96), "overshoot should clamp to sampling end");
    require(near(sampling_progress(2, 4, -3, 10), 0.06 + 0.90 * 0.25), "negative step should clamp to 0");
    require(near(sampling_progress(2, 4, 5, 0), 0.06 + 0.90 * 0.25), "steps<=0 should count in_chunk=0");
    require(near(sampling_progress(0, 4, 5, 10), 0.06 + 0.90 * 0.125), "chunk 0 should count as done=0");

    require(eta_seconds({Phase::Idle, 0, 10, 0, 4, 2.0f}) == -1.0, "idle ETA should be -1");
    require(eta_seconds({Phase::Done, 10, 10, 4, 4, 2.0f}) == -1.0, "done ETA should be -1");
    require(eta_seconds({Phase::Failed, 0, 10, 1, 4, 2.0f}) == -1.0, "failed ETA should be -1");
    require(eta_seconds({Phase::Cancelled, 0, 10, 1, 4, 2.0f}) == -1.0, "cancelled ETA should be -1");
    require(eta_seconds({Phase::LoadingDit, 0, 0, 0, 0, 0.0f}) == 12.0, "LoadingDit ETA should be 12");
    require(eta_seconds({Phase::Loading, 0, 0, 0, 0, 0.0f}) == 18.0, "Loading ETA should be 18");
    require(eta_seconds({Phase::Starting, 0, 0, 0, 0, 0.0f}) == -1.0, "Starting ETA should be -1");
    require(eta_seconds({Phase::Decoding, 0, 10, 1, 4, 2.0f}) == -1.0, "Decoding ETA should be -1");
    require(eta_seconds({Phase::Sampling, 4, 10, 2, 4, 2.0f}) == 55.0, "sampling ETA mid-step wrong");
    require(eta_seconds({Phase::Sampling, 0, 10, 2, 4, 2.0f}) == 63.0, "sampling ETA at step 0 should use full steps");
    require(eta_seconds({Phase::Sampling, 12, 10, 4, 4, 2.0f}) == 1.0, "sampling ETA should only leave decode for last chunk");
    require(eta_seconds({Phase::Sampling, 4, 10, 2, 4, 0.0f}) == -1.0, "zero step_seconds should not estimate");
    require(eta_seconds({Phase::Sampling, 4, 0, 2, 4, 2.0f}) == -1.0, "zero steps should not estimate");

    require(estimate_chunks("", 256) == 1, "empty text should estimate 1 chunk");
    const std::string sixty_four_zh = [] {
        std::string s;
        for (int i = 0; i < 64; ++i) s += "字";
        return s;
    }();
    require(sixty_four_zh.size() == 192, "fixture must be 64 UTF-8 code points");
    require(estimate_chunks(sixty_four_zh, 256) == 1, "64 chars with lt=256 should fit one chunk");
    require(estimate_chunks(sixty_four_zh + "多", 256) == 2, "65 chars with lt=256 should need two chunks");
    require(estimate_chunks(std::string(128, 'a'), 256) == 2, "128 ASCII chars with lt=256 should need two chunks");
    require(estimate_chunks(std::string(129, 'a'), 256) == 3, "129 ASCII chars with lt=256 should need three chunks");
    require(estimate_chunks(std::string(64, 'a'), 0) == 1, "lt<=0 should fall back to 256");
    require(estimate_chunks(std::string(9, 'a'), 100) == 1, "9 chars with lt=100 should fit one chunk");
    require(estimate_chunks(std::string(10, 'a'), 100) == 2, "10 chars with lt=100 should need two chunks");
    // lt=24 时 prompt_frames 被钳到 0，容量 24 帧 -> 每段 9 字（与 lt=100 的夹具同值，但来源不同）。
    require(estimate_chunks(std::string(5, 'a'), 24) == 1, "5 chars with lt=24 should fit one chunk");
    require(estimate_chunks(std::string(9, 'a'), 24) == 1, "9 chars with lt=24 should fit one chunk");
    require(estimate_chunks(std::string(10, 'a'), 24) == 2, "10 chars with lt=24 should need two chunks");
}

AppConfig base_rvc_config() {
    AppConfig cfg;
    cfg.rvc_root = "R:/rvc-root";
    cfg.rvc_model = "R:/models/a.pth";
    cfg.rvc_index = "R:/models/a.index";
    cfg.rvc_batch_output_dir.clear();
    cfg.rvc_pitch = 7;
    cfg.rvc_index_rate = 0.6f;
    cfg.rvc_protect = 0.2f;
    cfg.rvc_rms_mix = 0.8f;
    cfg.rvc_resample_sr = 48000;
    cfg.rvc_sid = 3;
    cfg.rvc_f0_method = 1;
    cfg.rvc_output_format = 0;
    cfg.rvc_bitrate = 256;
    cfg.rvc_use_fp16 = "auto";
    cfg.rvc_device = 0;
    cfg.rvc_device_index = 1;
    cfg.rvc_seed = -1;
    cfg.rvc_x_pad = -1;
    cfg.rvc_x_query = -1;
    cfg.rvc_x_center = -1;
    cfg.rvc_x_max = -1;
    return cfg;
}

void check_rvc_option_mapping(const AppConfig& cfg, const RvcOptions& o) {
    require(o.rvc_root == cfg.rvc_root, "rvc_root mapping wrong");
    require(o.model_path == cfg.rvc_model, "model_path mapping wrong");
    require(o.index_path == cfg.rvc_index, "index_path mapping wrong");
    require(o.pitch == cfg.rvc_pitch, "pitch mapping wrong");
    require(o.index_rate == cfg.rvc_index_rate, "index_rate mapping wrong");
    require(o.protect == cfg.rvc_protect, "protect mapping wrong");
    require(o.rms_mix == cfg.rvc_rms_mix, "rms_mix mapping wrong");
    require(o.resample_sr == cfg.rvc_resample_sr, "resample_sr mapping wrong");
    require(o.sid == cfg.rvc_sid, "sid mapping wrong");
    require(o.output_format == cfg.rvc_output_format, "output_format mapping wrong");
    require(o.bitrate_kbps == cfg.rvc_bitrate, "bitrate mapping wrong");
    require(o.use_cuda == (cfg.rvc_device == 1), "use_cuda mapping wrong");
    require(o.automatic_device == (cfg.rvc_device == 2), "automatic_device mapping wrong");
    require(o.use_directml == (cfg.rvc_device == 3), "use_directml mapping wrong");
    require(o.device_index == cfg.rvc_device_index, "device_index mapping wrong");
    require(o.fp16_mode == cfg.rvc_use_fp16, "fp16_mode mapping wrong");
    require(o.x_pad == cfg.rvc_x_pad && o.x_query == cfg.rvc_x_query && o.x_center == cfg.rvc_x_center &&
                o.x_max == cfg.rvc_x_max,
            "x_* mapping wrong");
}

void check_rvc_conversion_plan() {
    using namespace voc::workflows::conversion;
    require(rvc_output_extension(0) == ".wav" && rvc_output_extension(1) == ".wav" &&
                rvc_output_extension(2) == ".wav",
            "WAV bit depth formats should use .wav");
    require(rvc_output_extension(3) == ".flac" && rvc_output_extension(4) == ".mp3" &&
                rvc_output_extension(5) == ".m4a",
            "compressed format extensions wrong");
    require(rvc_output_extension(-1) == ".wav" && rvc_output_extension(99) == ".wav",
            "unknown output formats should fall back to .wav");

    TempDir tmp("rvc");
    const fs::path root = tmp.path;
    const std::string rvc_dir = utf8_path(root / "out" / "rvc");
    fs::create_directories(fs::path(rvc_dir));
    const std::string input = utf8_path(root / "input" / "foo.wav");
    write_file(fs::path(input));

    AppConfig cfg = base_rvc_config();
    cfg.output_dir = utf8_path(root / "out");
    cfg.rvc_f0_method = 2;
    cfg.rvc_device = 2;
    cfg.rvc_device_index = 4;
    cfg.rvc_use_fp16 = "on";
    cfg.rvc_seed = 42;
    cfg.rvc_x_pad = 10;
    cfg.rvc_x_query = 11;
    cfg.rvc_x_center = 12;
    cfg.rvc_x_max = 13;
    cfg.rvc_output_format = 4;

    RvcConversionInputs inputs;
    inputs.input = input;
    inputs.recursive = true; // ignored for single file
    inputs.overwrite = false;
    auto plan = plan_rvc_conversion(cfg, rvc_dir, inputs);
    require(!plan.batch && !plan.selected_files, "single file classified as batch");
    require(plan.input_label == input, "single input label should be original input");
    require(plan.options.output_wav == path_join(rvc_dir, "foo_rvc.mp3"), "single output path/ext wrong");
    require(plan.options.input_wav == input && plan.options.input_files.empty(), "single input fields wrong");
    require(!plan.options.batch && plan.options.output_dir.empty(), "single should not set batch fields");
    require(!plan.options.recursive, "single should not set recursive");
    check_rvc_option_mapping(cfg, plan.options);
    require(plan.options.fp16_mode == "on" && !plan.options.use_fp16, "fp16 tri-state should not set legacy bool");
    require(plan.options.f0_method == "fcpe", "f0_method 2 should map to fcpe");
    require(plan.options.output_format == 4 && plan.options.bitrate_kbps == 256, "format/bitrate mapping wrong");
    require(plan.options.seed == 42, "cfg seed mapping wrong");
    require(plan.options.use_cuda == false && plan.options.automatic_device == true && plan.options.use_directml == false,
            "device mode 2 should map to automatic_device");
    require(plan.options.device_index == 4, "device index mapping wrong");
    require(plan.options.x_pad == 10 && plan.options.x_query == 11 && plan.options.x_center == 12 &&
                plan.options.x_max == 13,
            "x_* split overrides mapping wrong");

    // 设备三态与 f0 映射逐项覆盖
    for (int device = 0; device <= 3; ++device) {
        AppConfig dc = base_rvc_config();
        dc.rvc_device = device;
        dc.rvc_f0_method = device; // 0 rmvpe, 1 pm, 2 fcpe, 3 fallback rmvpe
        auto p = plan_rvc_conversion(dc, rvc_dir, inputs);
        require(p.options.use_cuda == (device == 1), "use_cuda mapping wrong");
        require(p.options.automatic_device == (device == 2), "automatic_device mapping wrong");
        require(p.options.use_directml == (device == 3), "use_directml mapping wrong");
        require(p.options.f0_method == (device == 1 ? "pm" : device == 2 ? "fcpe" : "rmvpe"), "f0 mapping wrong");
    }
    // seed: -1 不固定，非负透传，测试覆盖优先
    {
        AppConfig sc = base_rvc_config();
        sc.rvc_seed = -1;
        auto p = plan_rvc_conversion(sc, rvc_dir, inputs);
        require(p.options.seed == -1, "negative cfg seed should map to -1");
        RvcConversionInputs over = inputs;
        over.seed_override = 0;
        auto p2 = plan_rvc_conversion(sc, rvc_dir, over);
        require(p2.options.seed == 0, "seed override 0 should take precedence");
        sc.rvc_seed = 17;
        over.seed_override.reset();
        auto p3 = plan_rvc_conversion(sc, rvc_dir, over);
        require(p3.options.seed == 17, "non-negative cfg seed should pass through");
    }

    // 格式扩展名 + 单文件重名后缀（_rvc / _rvc2 / _rvc3）
    {
        AppConfig fc = base_rvc_config();
        fc.rvc_output_format = 3;
        const std::string flac_input = utf8_path(root / "input" / "bar.wav");
        write_file(fs::path(flac_input));
        RvcConversionInputs in;
        in.input = flac_input;
        auto p = plan_rvc_conversion(fc, rvc_dir, in);
        require(p.options.output_wav == path_join(rvc_dir, "bar_rvc.flac"), "format 3 should use .flac");
        require(p.options.output_format == 3, "output_format should map 3");
    }
    {
        AppConfig mc = base_rvc_config();
        mc.rvc_output_format = 1;
        const std::string base = path_join(rvc_dir, "foo_rvc.wav");
        write_file(fs::path(base));
        auto p2 = plan_rvc_conversion(mc, rvc_dir, inputs);
        require(p2.options.output_wav == path_join(rvc_dir, "foo_rvc2.wav"), "second collision should use _rvc2");
        write_file(fs::path(p2.options.output_wav));
        auto p3 = plan_rvc_conversion(mc, rvc_dir, inputs);
        require(p3.options.output_wav == path_join(rvc_dir, "foo_rvc3.wav"), "third collision should use _rvc3");
    }
    {
        // 重名上限保持原行为：_rvc.._rvc99 全部存在时仍返回 _rvc99（i<100 的原有边界）。
        AppConfig cap = base_rvc_config();
        cap.rvc_output_format = 0;
        const std::string cap_input = utf8_path(root / "input" / "cap.wav");
        write_file(fs::path(cap_input));
        write_file(fs::path(path_join(rvc_dir, "cap_rvc.wav")));
        for (int i = 2; i < 100; ++i)
            write_file(fs::path(path_join(rvc_dir, "cap_rvc" + std::to_string(i) + ".wav")));
        RvcConversionInputs in;
        in.input = cap_input;
        auto p = plan_rvc_conversion(cap, rvc_dir, in);
        require(p.options.output_wav == path_join(rvc_dir, "cap_rvc99.wav"), "collision cap should stop at _rvc99");
    }

    // 批量：选中的 rvc_inputs 优先，即使 input 是单文件也走批量；覆盖批量选项映射
    {
        AppConfig bc = base_rvc_config();
        bc.rvc_batch_output_dir = utf8_path(root / "custom-batch-out");
        bc.rvc_seed = 5;
        const std::string f1 = utf8_path(root / "sel" / "a.wav");
        const std::string f2 = utf8_path(root / "sel" / "b.flac");
        write_file(fs::path(f1));
        write_file(fs::path(f2));
        const std::string plain_input = utf8_path(root / "input" / "foo.wav");
        RvcConversionInputs in;
        in.input = plain_input;
        in.selected_files = {f1, f2};
        in.recursive = true;
        in.overwrite = false;
        in.seed_override = 99;
        auto p = plan_rvc_conversion(bc, rvc_dir, in);
        require(p.batch && p.selected_files, "selected files should force batch even when input is a single file");
        require(p.input_label == "2 个文件", "selected files label wrong");
        require(p.options.batch && p.options.output_dir == bc.rvc_batch_output_dir, "batch output dir mapping wrong");
        require(!p.options.recursive, "selected files should disable recursive");
        require(!p.options.overwrite, "batch overwrite mapping wrong");
        require(p.options.input_wav == plain_input && p.options.input_files == std::vector<std::string>({f1, f2}),
                "selected files input mapping wrong");
        require(p.options.output_wav.empty(), "batch should not set output_wav");
        require(p.options.seed == 99, "seed override should apply in batch");
        require(p.options.fp16_mode == "auto" && p.options.use_cuda == false && p.options.automatic_device == false,
                "batch request config mapping wrong");
    }

    // 目录批量：input 是目录时 batch=true；空 rvc_batch_output_dir 回退 <out>/rvc；recursive 生效
    {
        AppConfig bc = base_rvc_config();
        const std::string dir_input = utf8_path(root / "batch_input");
        fs::create_directories(fs::path(dir_input));
        RvcConversionInputs in;
        in.input = dir_input;
        in.recursive = true;
        in.overwrite = true;
        auto p = plan_rvc_conversion(bc, rvc_dir, in);
        require(p.batch && !p.selected_files, "directory input should be batch");
        require(p.input_label == dir_input, "directory batch label should be input");
        require(p.options.batch && p.options.output_dir == rvc_dir, "empty batch output dir should fall back to rvc dir");
        require(p.options.recursive, "directory batch recursive should follow input");
        require(p.options.overwrite, "directory batch overwrite should follow input");
        require(p.options.input_files.empty() && p.options.output_wav.empty(), "directory batch should not carry files");
    }
}

void check_rvc_conversion_plan_invalid_paths_do_not_mutate() {
    using namespace voc::workflows::conversion;
    // 预留：计划函数只读 cfg/文件系统；此处用常量 cfg 验证调用前后字段保持（编译期 const 已保证不写）。
    AppConfig cfg = base_rvc_config();
    cfg.rvc_root = "unchanged";
    const AppConfig snapshot = cfg;
    TempDir tmp("rvc-no-mutate");
    const std::string rvc_dir = utf8_path(tmp.path / "rvc");
    fs::create_directories(fs::path(rvc_dir));
    RvcConversionInputs in;
    in.input = utf8_path(tmp.path / "missing.wav");
    auto p = plan_rvc_conversion(cfg, rvc_dir, in);
    require(p.options.output_wav == path_join(rvc_dir, "missing_rvc.wav"), "missing input still plans output path");
    require(cfg.rvc_root == snapshot.rvc_root && cfg.rvc_output_format == snapshot.rvc_output_format,
            "plan must not mutate cfg");
}

AppConfig base_realtime_config() {
    AppConfig cfg;
    cfg.rvc_root = "R:/rvc";
    cfg.rvc_model = "R:/rvc/base.pth";
    cfg.rt_model = "R:/rvc/rt.pth";
    cfg.rt_index = "R:/rvc/rt.index";
    cfg.rt_hostapi = "DirectSound";
    cfg.rt_wasapi_exclusive = true;
    cfg.rt_input_device = "Mic A";
    cfg.rt_output_device = "Speakers B";
    cfg.rt_sr_mode = 1;
    cfg.rt_pitch = 5;
    cfg.rt_formant = 0.25f;
    cfg.rt_index_rate = 0.4f;
    cfg.rt_rms_mix = 0.6f;
    cfg.rt_threshold = -42.0f;
    cfg.rt_f0_method = 2;
    cfg.rt_block_time = 0.125;
    cfg.rt_crossfade = 0.05;
    cfg.rt_extra_time = 1.5;
    cfg.rt_i_noise_reduce = true;
    cfg.rt_o_noise_reduce = true;
    cfg.rt_mode = 1;
    cfg.rvc_device = 0;
    cfg.rvc_device_index = 1;
    cfg.rvc_use_fp16 = "on";
    return cfg;
}

void check_realtime_config_mapping() {
    using namespace voc::workflows::conversion;
    AppConfig cfg = base_realtime_config();
    int queries = 0;
    auto count_query = [&] {
        ++queries;
        return std::optional<int>{7};
    };

    auto config = make_realtime_config(cfg, count_query);
    require(queries == 0, "auto CUDA query must not run for CPU config");
    require(config.rvc_root == cfg.rvc_root && config.model_path == cfg.rt_model, "root/model mapping wrong");
    require(config.index_path == cfg.rt_index, "index mapping wrong");
    require(config.host_api == "DirectSound", "explicit host api should be preserved");
    require(config.wasapi_exclusive && config.input_device == "Mic A" && config.output_device == "Speakers B",
            "device mapping wrong");
    require(!config.use_model_sample_rate, "rt_sr_mode=1 should use device sample rate");
    require(config.pitch == 5 && config.formant == 0.25f && config.index_rate == 0.4f && config.rms_mix == 0.6f,
            "pitch/formant/index/rms mapping wrong");
    require(config.threshold == -42.0f && config.f0_method == 2, "threshold/f0 mapping wrong");
    require(config.block_ms == 125.0 && config.crossfade_ms == 50.0 && config.extra_ms == 1500.0,
            "seconds to ms conversion wrong");
    require(config.input_denoise && config.output_denoise && config.mode == 1, "denoise/mode mapping wrong");
    require(!config.use_cuda && !config.automatic_device && !config.use_directml_features, "CPU device policy wrong");
    require(config.device_index == 1, "CPU config should keep configured device index");
    require(config.fp16_mode == "on" && config.use_cuda_graphs, "fp16/graph mapping wrong");

    // 默认值与回退：空 rt_model -> rvc_model；空 hostapi -> WASAPI；rt_sr_mode=0 -> 模型采样率
    {
        AppConfig c = base_realtime_config();
        c.rt_model.clear();
        c.rt_hostapi.clear();
        c.rt_sr_mode = 0;
        auto v = make_realtime_config(c);
        require(v.model_path == c.rvc_model, "empty rt_model should fall back to rvc_model");
        require(v.host_api == "WASAPI", "empty hostapi should fall back to WASAPI");
        require(v.use_model_sample_rate, "rt_sr_mode=0 should use model sample rate");
    }

    // 设备策略：显式 CUDA 不查询自动设备；DirectML 特性也不查询
    for (int device : {0, 1, 3}) {
        AppConfig c = base_realtime_config();
        c.rvc_device = device;
        c.rvc_device_index = 5;
        int calls = 0;
        auto v = make_realtime_config(c, [&] {
            ++calls;
            return std::optional<int>{7};
        });
        require(calls == 0, "auto CUDA query must only run for rvc_device==2");
        require(v.use_cuda == (device == 1), "explicit CUDA mapping wrong");
        require(!v.automatic_device, "non-auto should not set automatic_device");
        require(v.use_directml_features == (device == 3), "DirectML feature mapping wrong");
        require(v.device_index == 5, "non-auto should ignore query and keep configured index");
    }
    // Auto：查询一次；返回有效索引则覆盖；返回空则保留配置索引
    {
        AppConfig c = base_realtime_config();
        c.rvc_device = 2;
        c.rvc_device_index = 3;
        int calls = 0;
        auto v = make_realtime_config(c, [&] {
            ++calls;
            return std::optional<int>{2};
        });
        require(calls == 1, "auto device should query once");
        require(!v.use_cuda && v.automatic_device && !v.use_directml_features, "auto device flags wrong");
        require(v.device_index == 2, "auto device index should use query result");
        int calls2 = 0;
        auto v2 = make_realtime_config(c, [&] {
            ++calls2;
            return std::optional<int>{};
        });
        require(calls2 == 1 && v2.automatic_device && v2.device_index == 3, "empty auto query should keep cfg index");
        int calls3 = 0;
        auto v3 = make_realtime_config(c, {});
        require(calls3 == 0 && v3.automatic_device && v3.device_index == 3, "empty query callback should keep cfg index");
    }

    // live params 映射
    {
        auto live = make_realtime_live_params(cfg);
        require(live.pitch == 5 && live.formant == 0.25f && live.index_rate == 0.4f && live.rms_mix == 0.6f,
                "live params continuous mapping wrong");
        require(live.threshold == -42.0f && live.f0_method == 2 && live.input_denoise && live.output_denoise &&
                    live.mode == 1,
                "live params flags mapping wrong");
    }
}

void check_gsv_plan() {
    using namespace voc::workflows::gsv_plan;
    TempDir tmp("gsv");
    const fs::path root = tmp.path;

    AppConfig cfg;
    cfg.gsv_gpt_weights = utf8_path(root / "gpt.ckpt");
    cfg.gsv_sovits_weights = utf8_path(root / "sovits.pth");
    cfg.gsv_sovits_base = "";
    auto weights = configured_weights(cfg);
    require(weights.gpt == cfg.gsv_gpt_weights && weights.sovits == cfg.gsv_sovits_weights &&
                weights.sovits_base == cfg.gsv_sovits_base,
            "configured_weights mapping wrong");

    // 权重校验顺序/种类
    require(validate_weights({}).kind == WeightValidationKind::Ok, "empty weights should be valid");
    require(validate_weights({"", "", "base.pth"}).kind == WeightValidationKind::MissingSovits,
            "base without sovits should be MissingSovits");
    require(validate_weights({utf8_path(root / "missing.ckpt"), "", ""}).kind == WeightValidationKind::MissingFile &&
                validate_weights({utf8_path(root / "missing.ckpt"), "", ""}).path == utf8_path(root / "missing.ckpt"),
            "missing gpt should be MissingFile and report gpt path first");
    {
        const auto both_missing = validate_weights({utf8_path(root / "missing.ckpt"), utf8_path(root / "missing.pth"), ""});
        require(both_missing.kind == WeightValidationKind::MissingFile &&
                    both_missing.path == utf8_path(root / "missing.ckpt"),
                "gpt should be validated before sovits");
    }
    write_file(root / "gpt.ckpt");
    write_file(root / "sovits.pth");
    write_file(root / "base.pth");
    require(validate_weights({utf8_path(root / "gpt.ckpt"), utf8_path(root / "sovits.pth"), ""}).kind ==
                WeightValidationKind::Ok,
            "existing gpt+sovits should validate");
    require(validate_weights({utf8_path(root / "gpt.ckpt"), utf8_path(root / "sovits.pth"), utf8_path(root / "base.pth")})
                    .kind == WeightValidationKind::Ok,
            "existing gpt+sovits+base should validate");
    {
        const auto base_missing = validate_weights({utf8_path(root / "gpt.ckpt"), utf8_path(root / "sovits.pth"),
                                                    utf8_path(root / "missing_base.pth")});
        require(base_missing.kind == WeightValidationKind::MissingFile &&
                    base_missing.path == utf8_path(root / "missing_base.pth"),
                "missing base should be reported");
    }
    {
        fs::create_directories(root / "dir_as_weight");
        const auto dir_weight = validate_weights({utf8_path(root / "dir_as_weight"), "", ""});
        require(dir_weight.kind == WeightValidationKind::MissingFile &&
                    dir_weight.path == utf8_path(root / "dir_as_weight"),
                "directory should not count as regular weight file");
    }

    require(fp16_mode_from_config("auto") == voc::compute::gsv::Fp16Mode::Auto, "fp16 auto mapping wrong");
    require(fp16_mode_from_config("on") == voc::compute::gsv::Fp16Mode::On, "fp16 on mapping wrong");
    require(fp16_mode_from_config("off") == voc::compute::gsv::Fp16Mode::Off, "fp16 off mapping wrong");
    require(fp16_mode_from_config("") == voc::compute::gsv::Fp16Mode::Auto, "empty fp16 should default Auto");
    require(fp16_mode_from_config("ON") == voc::compute::gsv::Fp16Mode::Auto, "unknown fp16 should default Auto");

    // gpu_ignored_params：默认全部可传；逐项与累积顺序
    require(gpu_ignored_params(AppConfig{}).empty(), "default GSV params should have no ignored options");
    {
        AppConfig c;
        c.gsv_top_k = 99; // 可传，不应出现
        c.gsv_top_p = 0.9f;
        c.gsv_temperature = 0.8f;
        c.gsv_repetition_penalty = 1.2f;
        c.gsv_fragment_interval = 0.1f;
        c.gsv_sample_steps = 4;
        c.gsv_cfg_rate = 0.0f;
        c.gsv_use_fp16 = "on";
        require(gpu_ignored_params(c) == "top_p、temperature、repetition_penalty、fragment_interval、sample_steps、cfg_rate、fp16",
                "gpu_ignored_params order/content wrong");
        c.gsv_cfg_rate = -0.5f;
        c.gsv_use_fp16 = "auto";
        require(gpu_ignored_params(c) == "top_p、temperature、repetition_penalty、fragment_interval、sample_steps",
                "negative cfg_rate/auto fp16 should not be ignored");
    }

    // 输出名：固定时间戳格式，独立于系统时钟
    const std::string name = output_name(1'700'000'000);
    require(name.size() == 23 && name.starts_with("gsv_") && name.ends_with(".wav"), "gsv output name format wrong");
    for (std::size_t i : {4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u, 13u, 14u, 15u, 16u, 17u, 18u})
        require(std::isdigit(static_cast<unsigned char>(name[i])), "gsv output name timestamp not digits");
    require(output_name(1'700'000'000) == name && output_name(1'700'000'001) != name, "gsv output name not deterministic by timestamp");

    // make_request：逐字段核对 + 时间戳可复现
    AppConfig rc;
    rc.output_dir = utf8_path(root / "out");
    rc.gsv_models = utf8_path(root / "models");
    rc.gsv_frontend = utf8_path(root / "frontend");
    fs::create_directories(root / "frontend");
    rc.gsv_ref_wav = utf8_path(root / "ref.wav");
    rc.gsv_ref_text = "参考文本";
    rc.gsv_text = "待合成文本";
    rc.gsv_lang = "zh";
    rc.gsv_ref_lang = "";
    rc.gsv_split = "cut3";
    rc.gsv_top_k = 20;
    rc.gsv_top_p = 0.85f;
    rc.gsv_temperature = 1.2f;
    rc.gsv_repetition_penalty = 1.1f;
    rc.gsv_speed = 1.25f;
    rc.gsv_fragment_interval = 0.25f;
    rc.gsv_seed = 1234;
    rc.gsv_sample_steps = 8;
    rc.gsv_cfg_rate = 1.3f;
    rc.gsv_semantic_streaming = false;
    rc.gsv_batch_size = 3;
    rc.gsv_batch_threshold = 0.6f;
    rc.gsv_split_bucket = false;
    rc.gsv_cache_dit_mode = "f8";
    rc.gsv_cache_dit_fn = 6;
    rc.gsv_cache_dit_threshold = 0.03f;
    rc.gsv_cache_dit_warmup = 9;
    rc.gsv_cache_dit_downsample = 2;
    rc.gsv_use_flash_attention = false;
    rc.gsv_use_cuda_graph = false;
    rc.gsv_device = 1;
    rc.gsv_use_fp16 = "off";
    const auto req = make_request(rc, 1'700'000'000);
    require(req.models_dir == rc.gsv_models && req.data_dir == rc.gsv_frontend, "request model/frontend mapping wrong");
    require(req.ref_wav == rc.gsv_ref_wav && req.ref_text == rc.gsv_ref_text && req.text == rc.gsv_text,
            "request text/reference mapping wrong");
    require(req.ref_lang == "zh" && req.text_lang == "zh" && req.split_method == "cut3", "request language/split wrong");
    auto close = [](double a, double b) { return std::abs(a - b) <= 1e-6; };
    require(req.top_k == 20 && close(req.top_p, static_cast<double>(rc.gsv_top_p)) &&
                close(req.temperature, static_cast<double>(rc.gsv_temperature)) &&
                close(req.repetition_penalty, static_cast<double>(rc.gsv_repetition_penalty)),
            "request sampling params wrong");
    require(close(req.speed, static_cast<double>(rc.gsv_speed)) &&
                close(req.fragment_interval, static_cast<double>(rc.gsv_fragment_interval)) && req.seed == 1234,
            "request speed/seed wrong");
    require(req.sample_steps == 8 && close(req.cfg_rate, static_cast<double>(rc.gsv_cfg_rate)),
            "request CFM params wrong");
    require(req.batch_size == 3 && close(req.batch_threshold, static_cast<double>(rc.gsv_batch_threshold)) &&
                !req.split_bucket,
            "request batch params wrong");
    require(req.cache_dit.mode == "f8" && req.cache_dit.front_blocks == 6 &&
                close(req.cache_dit.threshold, static_cast<double>(rc.gsv_cache_dit_threshold)) &&
                req.cache_dit.warmup == 9 && req.cache_dit.downsample == 2 &&
                req.cache_dit.static_conditioning == false,
            "request cache_dit mapping wrong");
    require(!req.use_flash_attention && !req.use_cuda_graph, "request attention/graph flags wrong");
    require(req.use_cuda && req.fp16 == voc::compute::gsv::Fp16Mode::Off, "request device/fp16 mapping wrong");
    require(req.out_wav == path_join(path_join(rc.output_dir, "gsv"), output_name(1'700'000'000)),
            "request output path wrong");
    // R14（新契约，见 workflows/synthesis/gsv/gsv_plan.cpp）：桌面 GSV 只选 CPU/CUDA，CUDA 是「偏好」，
    // 因此 automatic_device=true 由插件选最优卡，device_index 保持默认 0；显式卡号只经服务 API
    // （automatic_device=false + device_index）表达。
    require(req.use_cuda && req.automatic_device && req.device_index == 0,
            "CUDA request should be a preference with automatic_device=true and default device_index");
    // CPU 请求：不启用 CUDA，也不声明自动设备。
    {
        AppConfig cpu_cfg = rc;
        cpu_cfg.gsv_device = 0;
        const auto cpu_req = make_request(cpu_cfg, 1'700'000'000);
        require(!cpu_req.use_cuda && !cpu_req.automatic_device && cpu_req.device_index == 0,
                "CPU request must not enable CUDA or automatic device");
    }

    // ref_lang 为空回退 gsv_lang；非空单独保留；cfg_rate<0 -> NaN；semantic streaming 强制 batch=1；无 frontend 为空
    {
        AppConfig c = rc;
        c.gsv_lang = "ja";
        c.gsv_ref_lang = "";
        c.gsv_cfg_rate = -1.0f;
        c.gsv_semantic_streaming = true;
        c.gsv_batch_size = 4;
        c.gsv_frontend = utf8_path(root / "no-such-frontend");
        c.gsv_cache_dit_fn = -1;
        auto r = make_request(c, 1'700'000'000);
        require(r.ref_lang == "ja" && r.text_lang == "ja", "empty ref_lang should fall back to gsv_lang");
        require(std::isnan(r.cfg_rate), "negative cfg_rate should become NaN");
        require(r.batch_size == 1, "semantic streaming should force batch_size=1");
        require(r.data_dir.empty(), "missing frontend dir should leave data_dir empty");
        require(!r.cache_dit.front_blocks.has_value(), "negative cache fn should leave front_blocks unset");
        c.gsv_ref_lang = "yue";
        require(make_request(c, 1'700'000'000).ref_lang == "yue", "explicit ref_lang should be preserved");
    }

    // inputs_ready
    require(!inputs_ready(rc), "missing ref wav should make inputs not ready");
    write_file(root / "ref.wav");
    require(inputs_ready(rc), "existing ref wav + nonempty texts should be ready");
    {
        AppConfig c = rc;
        c.gsv_ref_text = " \t\n";
        require(!inputs_ready(c), "whitespace ref_text should not be ready");
        c = rc;
        c.gsv_text = "  ";
        require(!inputs_ready(c), "whitespace gsv_text should not be ready");
        c = rc;
        c.gsv_ref_wav = utf8_path(root / "missing_ref.wav");
        require(!inputs_ready(c), "missing ref wav should not be ready");
    }
}

void check_result_catalog() {
    using namespace voc::workflows::assets;
    TempDir tmp("results");
    const fs::path root = tmp.path / "out";
    const fs::path longcat = root / "longcat";
    const fs::path gsv_dir = root / "gsv";
    const fs::path rvc = root / "rvc";
    fs::create_directories(root / "gsv" / "nested");

    struct Entry {
        fs::path path;
        int offset;
    };
    const std::vector<Entry> entries = {
        {longcat / "long_a.wav", 10},
        {longcat / "long_ignore.txt", 70},
        {gsv_dir / "gsv_b.flac", 50},
        {gsv_dir / "gsv_upper.FLAC", 75},
        {gsv_dir / "nested" / "too_deep.wav", 80},
        {rvc / "rvc_c.mp3", 30},
        {rvc / "rvc_d.wav", 20},
        {root / "old_legacy.wav", 40},
        {root / "root_file.ogg", 60},
    };
    for (const auto& e : entries) {
        write_file(e.path, "audio-" + e.path.filename().string());
        set_mtime(e.path, e.offset);
    }

    std::size_t probe_calls = 0;
    AudioProbe probe = [&](const std::string& path, AudioProbeInfo& out) {
        ++probe_calls;
        require(path_extension(path) == ".wav", "probe should only be called for .wav files");
        if (fs::path(path).filename() == "rvc_d.wav") return false; // unreadable WAV header
        out.sample_rate = 44100;
        out.channels = 2;
        out.seconds = 1.5f;
        return true;
    };
    const auto items = scan_results(utf8_path(root), {}, probe);
    require(probe_calls == 3, "probe should run for exactly 3 accepted .wav files");
    require(items.size() == 7, "unexpected accepted result count");
    const std::vector<std::string> expected_order = {"gsv_upper.FLAC", "root_file.ogg", "gsv_b.flac", "old_legacy.wav",
                                                     "rvc_c.mp3", "rvc_d.wav", "long_a.wav"};
    for (std::size_t i = 0; i < items.size(); ++i)
        require(fs::path(items[i].path).filename().string() == expected_order[i],
                "result order wrong at index " + std::to_string(i) + ": " + items[i].name);
    for (std::size_t i = 1; i < items.size(); ++i)
        require(items[i - 1].write_time >= items[i].write_time, "results not sorted descending by write_time");

    auto find = [&](std::string_view name) -> const ResultItem& {
        for (const auto& item : items)
            if (item.name == name) return item;
        throw std::runtime_error("missing expected result " + std::string(name));
    };
    const auto& legacy = find("old_legacy.wav");
    require(legacy.module == "longcat" && legacy.format == "WAV" && legacy.sample_rate == 44100 &&
                legacy.channels == 2 && legacy.seconds == 1.5f && legacy.bytes == std::string("audio-old_legacy.wav").size() &&
                legacy.path == path_join(utf8_path(root), "old_legacy.wav"),
            "legacy root WAV metadata/module wrong");
    const auto& long_a = find("long_a.wav");
    require(long_a.module == "longcat" && long_a.format == "WAV" && long_a.sample_rate == 44100 &&
                long_a.channels == 2 && long_a.seconds == 1.5f,
            "longcat subdir WAV metadata wrong");
    const auto& rvc_d = find("rvc_d.wav");
    require(rvc_d.module == "rvc" && rvc_d.sample_rate == 0 && rvc_d.channels == 0 && rvc_d.seconds == 0.0f,
            "failed WAV probe should keep metadata unknown");
    const auto& gsv_b = find("gsv_b.flac");
    require(gsv_b.module == "gsv" && gsv_b.format == "FLAC" && gsv_b.sample_rate == 0 && gsv_b.seconds == 0.0f,
            "flac mapping wrong");
    const auto& gsv_upper = find("gsv_upper.FLAC");
    require(gsv_upper.module == "gsv" && gsv_upper.format == "FLAC",
            "path_extension lowercases extensions, so uppercase FLAC should be accepted and labelled FLAC");
    const auto& rvc_c = find("rvc_c.mp3");
    require(rvc_c.module == "rvc" && rvc_c.format == "MP3", "rvc mp3 mapping wrong");
    const auto& root_ogg = find("root_file.ogg");
    require(root_ogg.module == "longcat" && root_ogg.format == "OGG", "root ogg mapping wrong");

    // 默认探测为空不应污染元数据
    {
        const auto no_probe = scan_results(utf8_path(root));
        require(no_probe.size() == 7, "default scan should include all accepted files");
        for (const auto& item : no_probe)
            require(item.sample_rate == 0 && item.channels == 0 && item.seconds == 0.0f,
                    "default scan must not populate WAV metadata");
    }

    // 不存在的目录/空目录返回空
    require(scan_results(utf8_path(tmp.path / "missing")).empty(), "missing output dir should scan empty");
    fs::create_directories(tmp.path / "empty");
    require(scan_results(utf8_path(tmp.path / "empty")).empty(), "empty output dir should scan empty");

    // 取消：已请求 stop 时不再收集
    {
        std::stop_source stop;
        stop.request_stop();
        require(scan_results(utf8_path(root), stop.get_token(), probe).empty(), "stopped scan should return empty");
        std::stop_source stop2;
        stop2.request_stop();
        require(scan_results(utf8_path(root), stop2.get_token()).empty(), "stopped scan without probe should return empty");
    }

    // 扩展名/标签规则
    for (const std::string_view ext : {".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".wma"})
        require(is_audio_output_extension(ext), "expected accepted extension: " + std::string(ext));
    const std::string_view rejected[] = {std::string_view(""), std::string_view(".WAV"), std::string_view(".txt"),
                                         std::string_view("wav"), std::string_view(".wave"), std::string_view(".opus")};
    for (const auto ext : rejected)
        require(!is_audio_output_extension(ext), "extension should be rejected: " + std::string(ext));
    require(audio_format_label("a/b.FLAC") == "FLAC", "format label should uppercase extension");
    require(audio_format_label("noext") == "", "format label without extension should be empty");
    require(audio_format_label("x.dir/file.m4a") == "M4A", "format label should use last extension");
}

void check_registered_result_merge() {
    using namespace voc::workflows::assets;
    TempDir tmp("result-registry");
    const fs::path root = tmp.path / "out";
    const fs::path custom = tmp.path / "custom-out";
    const fs::path scanned_file = root / "rvc" / "a.wav";
    const fs::path custom_file = custom / "nested" / "b.wav";
    write_file(scanned_file);
    write_file(custom_file);
    // set_mtime 的参数是相对当前时间的偏移（秒）；登记项的 write_time 与扫描口径一致用 Unix 秒。
    set_mtime(scanned_file, -20);
    set_mtime(custom_file, -10);

    // R17：路径身份规范化——大小写/点段/分隔符不同的同一文件相等，不同文件不相等。
    const std::string key = result_identity(utf8_path(scanned_file));
    require(!key.empty(), "result identity must not be empty");
    require(key == result_identity(utf8_path(root / "rvc" / "A.WAV")), "identity must fold case");
    require(key == result_identity(utf8_path(root / "rvc" / "sub" / ".." / "a.wav")),
            "identity must normalize dot segments");
    require(key != result_identity(utf8_path(custom_file)), "different files must have different identity");

    // 目录扫描只覆盖默认目录；登记表补上自定义目录产物（模块 + 任务来源 + 时间）。
    const auto scanned = scan_results(utf8_path(root));
    require(scanned.size() == 1 && scanned.front().name == "a.wav", "default scan should only see default dirs");
    ResultItem registered;
    registered.path = utf8_path(custom_file);
    registered.name = "b.wav";
    registered.module = "rvc";
    registered.format = "WAV";
    registered.origin = "RVC 批量转换";
    const auto scanned_a = scan_results(utf8_path(root));
    require(scanned_a.size() == 1 && scanned_a.front().name == "a.wav", "scanned fixture present for write_time baseline");
    registered.write_time = scanned_a.front().write_time + 10;
    std::vector<ResultItem> merged = scanned;
    merge_result_items(merged, {registered});
    require(merged.size() == 2, "registry entry must be merged with the scan");
    require(merged.front().name == "b.wav" && merged.front().origin == "RVC 批量转换",
            "merged results must stay sorted by write_time and keep the origin");
    require(contains_result_path(merged, utf8_path(custom_file)), "custom output must be selectable");

    // 同一文件的不同写法只保留一项（扫描项优先）。
    ResultItem duplicate = registered;
    duplicate.path = utf8_path(custom / "nested" / "." / "B.WAV");
    duplicate.origin = "重复登记";
    merge_result_items(merged, {duplicate});
    require(merged.size() == 2, "duplicate identities must be merged away");
    require(merged.front().origin == "RVC 批量转换", "first registered origin must win");

    // 重扫只看到默认目录时，自定义目录产物仍在结果集中（选中项不被清空）。
    std::vector<ResultItem> after_rescan = scan_results(utf8_path(root));
    merge_result_items(after_rescan, {registered});
    require(contains_result_path(after_rescan, utf8_path(custom_file)),
            "custom output must survive a rescan of the default directory");
    // 默认目录文件被删除后，登记项仍保留。
    {
        std::error_code error;
        fs::remove(scanned_file, error);
        require(!error, "failed to remove scanned fixture: " + error.message());
    }
    std::vector<ResultItem> rescanned = scan_results(utf8_path(root));
    merge_result_items(rescanned, {registered});
    require(contains_result_path(rescanned, utf8_path(custom_file)),
            "registry entries must survive deletion of unrelated scan items");
    // 默认目录的递归子目录同样不在目录扫描范围内：登记后可见（R17 递归输入保留相对子目录）。
    const fs::path deep_file = root / "rvc" / "deep" / "d.wav";
    write_file(deep_file);
    const auto deep_scan = scan_results(utf8_path(root));
    require(!contains_result_path(deep_scan, utf8_path(deep_file)),
            "non-recursive default scan must not see nested outputs");
    ResultItem deep;
    deep.path = utf8_path(deep_file);
    deep.name = "d.wav";
    deep.module = "rvc";
    deep.origin = "RVC 批量转换";
    deep.write_time = 5;
    std::vector<ResultItem> with_deep = deep_scan;
    merge_result_items(with_deep, {registered, deep});
    require(contains_result_path(with_deep, utf8_path(deep_file)),
            "registered nested outputs must appear in the merged result list");
    // 进程重启（登记表为空）时只剩目录扫描结果：外部目录产物不再可见，这是文档口径。
    const auto restarted = scan_results(utf8_path(root));
    require(!contains_result_path(restarted, utf8_path(custom_file)),
            "after restart without registry only default directory outputs are visible");
    std::vector<ResultItem> current{registered};
    current.front().origin = "再次转换";
    std::ofstream(custom_file, std::ios::binary | std::ios::trunc) << "replacement";
    refresh_registered_results(current);
    merge_result_items(current, {registered});
    require(current.size() == 1 && current.front().bytes == 11 && current.front().origin == "再次转换",
            "new registration must replace metadata and origin for the same path");
    fs::remove(custom_file);
    refresh_registered_results(current);
    require(current.empty(), "rescan must remove missing registered files");
    std::println("[OK] registered result merge (R17)");
}

void run(std::string_view name, void (*fn)()) {
    fn();
    std::println("[OK] {}", name);
}

} // namespace

int main() {
    try {
        run("longcat progress/ETA/estimate_chunks", check_longcat_progress_and_eta);
        run("rvc conversion plan", check_rvc_conversion_plan);
        run("rvc conversion plan no-mutate", check_rvc_conversion_plan_invalid_paths_do_not_mutate);
        run("realtime config mapping", check_realtime_config_mapping);
        run("gsv request/validation/weights", check_gsv_plan);
        run("result catalog scan", check_result_catalog);
        run("registered result merge", check_registered_result_merge);
        std::println("backend.workflow checks passed");
        return 0;
    } catch (const std::exception& error) {
        std::println(std::cerr, "backend.workflow failed: {}", error.what());
        return 1;
    }
}
