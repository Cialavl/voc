// Standalone console smoke harness for the real RVC service runtime.
//
// Scope: exercises voc::RvcConversionSession (offline inference through the Torch
// backend with real weights) and voc::audio::run_realtime_selftest (TorchGate +
// RealtimeEngine synthesis; optional WASAPI duplex). It never opens a GUI and writes
// only to the output paths given on the command line.
//
// CMake wiring (owned by lead, code/tests/CMakeLists.txt):
//   add_executable(voc_rvc_runtime_smoke EXCLUDE_FROM_ALL backend/rvc_runtime_smoke.cpp)
//   voc_configure_msvc(voc_rvc_runtime_smoke)
//   target_link_libraries(voc_rvc_runtime_smoke PRIVATE voc_inference voc_rvc_conversion
//       voc_rvc_service_modules voc_foundation)
//   set_target_properties(voc_rvc_runtime_smoke PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
// Run with artifacts/bin prepended to PATH (DLL search for optional GPU plugins / codecs).

#include <cstdlib>
#include <cstdio>

#include "../../backend/inference/service/inference/whisper/detail/token_capacity.h"
#include "../../backend/inference/service/inference/funasr/auxiliary_state.h"

import std;
import voc.inference.service.rvc;
import voc.inference.service.rvc.model_tools;

namespace {

void usage() {
    std::println("usage:");
    std::println("  rvc_runtime_smoke convert --root DIR --model PTH --input WAV --output WAV");
    std::println("      [--device cpu|auto|cuda|dml] [--fp16 auto|on|off] [--pitch N]");
    std::println("      [--index-rate F] [--index PATH] [--f0 rmvpe|pm|fcpe] [--seed N]");
    std::println("      [--cancel-after-ms N] [--reuse-after-cancel] [--protect F] [--rms-mix F] [--runner]");
    std::println("      [--batch-check] Run isolated mixed-result and cancellation checks under the output directory.");
    std::println("      --runner: go through voc::RvcRunner (GPU plugin voc_torch_gpu.dll for cuda/auto; auto falls back)");
    std::println("  rvc_runtime_smoke realtime --root DIR --model PTH --workspace DIR");
    std::println("      [--device cpu|auto|cuda] [--fp16 auto|on|off] [--f0 rmvpe|pm|fcpe]");
    std::println("      [--block-ms F] [--index-rate F] [--pitch N] [--seconds N]");
    std::println("      [--no-device] [--skip-model]");
    std::println("  rvc_runtime_smoke policy");
    std::println("      pure header-policy checks: Whisper -5 token growth + auxiliary CUDA/auto session state");
    std::println("  rvc_runtime_smoke modeltools inspect <model.pth>");
    std::println("  rvc_runtime_smoke modeltools show-info <model.pth>");
    std::println("  rvc_runtime_smoke modeltools merge <a.pth> <b.pth> <out.pth> [--alpha F] [--force] [--cancel|--cancel-during-write|--cancel-after-write]");
    std::println("  rvc_runtime_smoke modeltools extract-small <source.pth> <out.pth> [--force] [--no-half] [--version v1|v2] [--sr 32k|40k|48k] [--f0 0|1]");
    std::println("  rvc_runtime_smoke modeltools change-info <source.pth> <out.pth> <info> [--force]");
}

bool environment_flag(const char* name) {
    char* value = nullptr;
    std::size_t length = 0;
    if (_dupenv_s(&value, &length, name) != 0 || value == nullptr) return false;
    const bool present = length > 1;
    std::free(value);
    return present;
}

std::uintmax_t file_bytes(const std::string& path) {
    std::error_code error;
    const auto size = std::filesystem::file_size(std::filesystem::path(path), error);
    return error ? 0 : size;
}

struct ConvertArgs {
    std::string root, model, input, output;
    std::string device = "cpu";
    std::string fp16 = "auto";
    std::string f0 = "rmvpe";
    std::string index;
    int pitch = 0;
    float index_rate = 0.0F;
    float protect = 0.33F;
    float rms_mix = 1.0F;
    int seed = -1;
    int cancel_after_ms = -1;
    bool reuse_after_cancel = false;
    bool runner = false;
};

voc::RvcOptions make_options(const ConvertArgs& args, const std::string& output) {
    voc::RvcOptions options;
    options.input_wav = args.input;
    options.output_wav = output;
    options.rvc_root = args.root;
    options.model_path = args.model;
    options.index_path = args.index;
    options.pitch = args.pitch;
    options.index_rate = args.index_rate;
    options.protect = args.protect;
    options.rms_mix = args.rms_mix;
    options.sid = 0;
    options.f0_method = args.f0;
    options.output_format = 0;
    options.seed = args.seed;
    if (args.device == "cpu") {
        options.use_cuda = false;
        options.automatic_device = false;
        options.use_directml = false;
    } else if (args.device == "cuda") {
        options.use_cuda = true;
        options.automatic_device = false;
        options.use_directml = false;
    } else if (args.device == "auto") {
        options.use_cuda = false;
        options.automatic_device = true;
        options.use_directml = false;
    } else if (args.device == "dml") {
        options.use_cuda = false;
        options.automatic_device = false;
        options.use_directml = true;
    }
    options.device_index = 0;
    options.use_fp16 = false;
    options.fp16_mode = args.fp16;
    return options;
}

struct RunReport {
    voc::RvcOutcome outcome;
    bool device_ok = false;
    bool output_nonempty = false;
    bool expectation_ok = false;
};

RunReport run_once(voc::RvcConversionSession& session, const ConvertArgs& args,
                   const std::string& output, int cancel_after_ms, bool expect_cancelled,
                   const char* tag) {
    std::println("[smoke] === {} -> {} (device={} fp16={} cancel_after_ms={}) ===", tag, output,
                 args.device, args.fp16, cancel_after_ms);
    std::fflush(stdout);
    std::atomic<bool> cancel_requested{false};
    std::thread timer;
    voc::RvcConversionEvents events;
    events.log = [](const std::string& text, int level) {
        std::println("[rvc][L{}] {}", level, text);
        std::fflush(stdout);
    };
    events.progress = [](float fraction, const std::string& stage) {
        std::println("[rvc][progress {:.2f}] {}", static_cast<double>(fraction), stage);
        std::fflush(stdout);
    };
    if (cancel_after_ms >= 0) {
        events.cancelled = [&cancel_requested] { return cancel_requested.load(); };
    }
    if (cancel_after_ms >= 0) {
        timer = std::thread([&cancel_requested, cancel_after_ms] {
            std::this_thread::sleep_for(std::chrono::milliseconds(cancel_after_ms));
            cancel_requested.store(true);
        });
    }
    RunReport report;
    report.outcome = session.run(make_options(args, output), events);
    if (timer.joinable()) timer.join();
    const auto& outcome = report.outcome;
    const auto bytes = file_bytes(output);
    report.output_nonempty = bytes > 0;
    std::println("[smoke] outcome tag={} ok={} cancelled={} error=\"{}\" device=\"{}\" out_path=\"{}\" out_exists={} out_bytes={} audio_seconds={:.3f} elapsed_seconds={:.3f} batch={} batch_total={} batch_ok={}",
                 tag, outcome.ok, outcome.cancelled, outcome.error, outcome.device, outcome.out_path,
                 std::filesystem::exists(std::filesystem::path(output)), bytes,
                 static_cast<double>(outcome.audio_seconds), outcome.elapsed_seconds, outcome.batch,
                 outcome.batch_total, outcome.batch_ok);
    std::fflush(stdout);
    if (args.device == "cpu") {
        report.device_ok = outcome.device == "cpu";
    } else if (args.device == "cuda") {
        report.device_ok = outcome.device.starts_with("cuda:");
    } else if (args.device == "dml") {
        report.device_ok = outcome.device.starts_with("directml:");
    } else {
        report.device_ok = !outcome.device.empty();
    }
    if (expect_cancelled) {
        report.expectation_ok = outcome.cancelled && !outcome.ok && outcome.device.empty() &&
                                outcome.error.empty() && !report.output_nonempty;
    } else {
        report.expectation_ok = outcome.ok && !outcome.cancelled && report.device_ok &&
                                report.output_nonempty;
        if (args.device == "cpu") report.expectation_ok = report.expectation_ok && outcome.device == "cpu";
    }
    std::println("[smoke] checks tag={} expected_cancelled={} device_ok={} output_nonempty={} expectation_ok={}",
                 tag, expect_cancelled, report.device_ok, report.output_nonempty, report.expectation_ok);
    std::fflush(stdout);
    return report;
}

RunReport run_runner_once(const ConvertArgs& args, const std::string& output, const char* tag) {
    std::println("[smoke] === {} -> {} (runner=1 device={} fp16={}) ===", tag, output, args.device, args.fp16);
    std::fflush(stdout);
    RunReport report;
    voc::RvcRunner runner;
    if (!runner.start(make_options(args, output))) {
        std::println(stderr, "[smoke] RvcRunner::start returned false");
        report.expectation_ok = false;
        return report;
    }
    while (runner.running()) {
        for (const auto& line : runner.drain_lines()) {
            std::println("[rvc][L{}] {}", line.level, line.text);
        }
        voc::RvcProgress progress;
        if (runner.take_progress(progress)) {
            std::println("[rvc][progress {:.2f}] {}", static_cast<double>(progress.fraction), progress.stage);
        }
        std::fflush(stdout);
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
    }
    for (const auto& line : runner.drain_lines()) {
        std::println("[rvc][L{}] {}", line.level, line.text);
    }
    voc::RvcProgress progress;
    if (runner.take_progress(progress)) {
        std::println("[rvc][progress {:.2f}] {}", static_cast<double>(progress.fraction), progress.stage);
    }
    if (!runner.take_outcome(report.outcome)) {
        std::println("[smoke] no RvcOutcome published by RvcRunner");
        std::fflush(stdout);
        return report;
    }
    const auto& outcome = report.outcome;
    const auto bytes = file_bytes(output);
    report.output_nonempty = bytes > 0;
    std::println("[smoke] outcome tag={} ok={} cancelled={} error=\"{}\" device=\"{}\" out_path=\"{}\" out_exists={} out_bytes={} audio_seconds={:.3f} elapsed_seconds={:.3f}",
                 tag, outcome.ok, outcome.cancelled, outcome.error, outcome.device, outcome.out_path,
                 std::filesystem::exists(std::filesystem::path(output)), bytes,
                 static_cast<double>(outcome.audio_seconds), outcome.elapsed_seconds);
    std::fflush(stdout);
    if (args.device == "cpu") {
        report.device_ok = outcome.device == "cpu";
    } else if (args.device == "cuda") {
        report.device_ok = outcome.device.starts_with("cuda:");
    } else if (args.device == "dml") {
        report.device_ok = outcome.device.starts_with("directml:");
    } else {
        report.device_ok = !outcome.device.empty();
    }
    report.expectation_ok = outcome.ok && !outcome.cancelled && report.device_ok && report.output_nonempty;
    if (args.device == "cpu") report.expectation_ok = report.expectation_ok && outcome.device == "cpu";
    std::println("[smoke] checks tag={} device_ok={} output_nonempty={} expectation_ok={}", tag,
                 report.device_ok, report.output_nonempty, report.expectation_ok);
    std::fflush(stdout);
    return report;
}

int check_runner_batch(const ConvertArgs& args) {
    namespace fs = std::filesystem;
    const auto utf8 = [](const fs::path& path) {
        const auto text = path.generic_u8string();
        return std::string(reinterpret_cast<const char*>(text.data()), text.size());
    };
    const auto root = fs::path(args.output) /
        std::format("batch-{}", std::chrono::steady_clock::now().time_since_epoch().count());
    if (!fs::create_directories(root)) throw std::runtime_error("batch fixture already exists");
    const auto source = root / "input";
    const auto destination = root / "output";
    fs::create_directories(source / "a");
    fs::create_directories(source / "b");
    fs::create_directories(destination);
    const auto first = source / "a" / L"ÄЖΣ.wav";
    const auto second = source / "b" / L"äжσ.wav";
    fs::copy_file(args.input, first);
    fs::copy_file(args.input, second);
    fs::copy_file(args.input, source / "keep.wav");
    std::ofstream(source / "invalid.wav") << "invalid";
    std::ofstream(destination / "keep.wav") << "keep";

    auto options = make_options(args, {});
    options.batch = true;
    options.input_wav = utf8(source);
    options.output_dir = utf8(destination);
    options.input_files = {utf8(first), utf8(second), utf8(source / "invalid.wav"), utf8(source / "keep.wav")};
    options.overwrite = false;
    const auto run = [&](bool cancel) {
        voc::RvcRunner runner;
        if (!runner.start(options)) throw std::runtime_error("batch runner did not start");
        bool requested = false;
        while (runner.running()) {
            for (const auto& line : runner.drain_lines()) {
                if (line.level == 4) std::println("[batch] {}", line.text);
                if (cancel && !requested && line.text.starts_with("(1/") && line.text.contains("完成")) {
                    runner.cancel();
                    requested = true;
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        voc::RvcOutcome result;
        if (!runner.take_outcome(result)) throw std::runtime_error("batch outcome missing");
        std::println("[batch] total={} ok={} skipped={} failed={} cancelled={} device={} paths={} failures={} error={}",
                     result.batch_total, result.batch_ok, result.batch_skipped, result.batch_failed, result.cancelled,
                     result.device, result.out_paths.size(), result.failures.size(), result.error);
        const bool device = args.device == "cuda" ? result.device.starts_with("cuda:") :
                            args.device == "cpu" ? result.device == "cpu" : !result.device.empty();
        if (!device || result.ok || !result.batch || result.cancelled != cancel ||
            result.out_paths.size() != static_cast<std::size_t>(result.batch_ok) ||
            result.failures.size() != static_cast<std::size_t>(result.batch_failed)) return false;
        if (cancel) return requested && result.batch_total == 2 && result.batch_ok == 1 &&
                           !result.batch_failed && !result.batch_skipped;
        return result.batch_total == 4 && result.batch_ok == 2 && result.batch_skipped == 1 &&
               result.batch_failed == 1 && fs::file_size(destination / L"ÄЖΣ.wav") > 44 &&
               fs::file_size(destination / L"äжσ_2.wav") > 44 && fs::file_size(destination / "keep.wav") == 4;
    };
    if (!run(false)) return 1;
    options.input_files.resize(2);
    options.overwrite = true;
    return run(true) ? 0 : 1;
}

int run_convert(int argc, char** argv) {
    ConvertArgs args;
    bool batch_check = false;
    for (int i = 0; i < argc; ++i) {
        const std::string_view key(argv[i]);
        const auto value = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + std::string(key));
            return argv[++i];
        };
        const auto number = [&]() -> int {
            const auto text = value();
            std::size_t used = 0;
            int parsed = 0;
            try { parsed = std::stoi(text, &used); } catch (...) { used = 0; }
            if (used != text.size()) throw std::runtime_error("invalid integer for " + std::string(key) + ": " + text);
            return parsed;
        };
        const auto real = [&]() -> float {
            const auto text = value();
            std::size_t used = 0;
            float parsed = 0.0F;
            try { parsed = std::stof(text, &used); } catch (...) { used = 0; }
            if (used != text.size()) throw std::runtime_error("invalid number for " + std::string(key) + ": " + text);
            return parsed;
        };
        if (key == "--root") args.root = value();
        else if (key == "--model") args.model = value();
        else if (key == "--input") args.input = value();
        else if (key == "--output") args.output = value();
        else if (key == "--device") args.device = value();
        else if (key == "--fp16") args.fp16 = value();
        else if (key == "--f0") args.f0 = value();
        else if (key == "--index") args.index = value();
        else if (key == "--index-rate") args.index_rate = real();
        else if (key == "--protect") args.protect = real();
        else if (key == "--rms-mix") args.rms_mix = real();
        else if (key == "--pitch") args.pitch = number();
        else if (key == "--seed") args.seed = number();
        else if (key == "--cancel-after-ms") args.cancel_after_ms = number();
        else if (key == "--reuse-after-cancel") args.reuse_after_cancel = true;
        else if (key == "--runner") args.runner = true;
        else if (key == "--batch-check") batch_check = true;
        else { std::println(stderr, "unknown convert option: {}", key); usage(); return 2; }
    }
    if (args.root.empty() || args.model.empty() || args.input.empty() || args.output.empty()) {
        std::println(stderr, "convert requires --root --model --input --output");
        usage();
        return 2;
    }
    if (args.device != "cpu" && args.device != "cuda" && args.device != "auto" && args.device != "dml") {
        std::println(stderr, "unsupported --device: {}", args.device);
        return 2;
    }
    if (args.fp16 != "auto" && args.fp16 != "on" && args.fp16 != "off") {
        std::println(stderr, "unsupported --fp16: {}", args.fp16);
        return 2;
    }
    if (batch_check) return check_runner_batch(args);
    std::println("[smoke] rvc offline conversion: root={} model={} input={} device={} fp16={} f0={} pitch={} index_rate={}",
                 args.root, args.model, args.input, args.device, args.fp16, args.f0, args.pitch,
                 static_cast<double>(args.index_rate));
    std::fflush(stdout);
    const auto parent = std::filesystem::path(args.output).parent_path();
    if (!parent.empty()) {
        std::error_code error;
        std::filesystem::create_directories(parent, error);
    }
    voc::RvcConversionSession session;
    if (args.reuse_after_cancel) {
        const int cancel_ms = args.cancel_after_ms >= 0 ? args.cancel_after_ms : 1;
        const std::string cancelled_output = args.output + ".cancelled.wav";
        const std::string reused_output = args.output + ".reused.wav";
        std::error_code error;
        std::filesystem::remove(std::filesystem::path(cancelled_output), error);
        const auto first = run_once(session, args, args.output, -1, false, "reuse-1");
        const auto second = run_once(session, args, cancelled_output, cancel_ms, true, "reuse-2-cancel");
        const auto third = run_once(session, args, reused_output, -1, false, "reuse-3-after-cancel");
        const bool pass = first.expectation_ok && second.expectation_ok && third.expectation_ok;
        std::println("[smoke] RESULT reuse-after-cancel={}", pass ? "PASS" : "FAIL");
        return pass ? 0 : 1;
    }
    if (args.runner) {
        const auto report = run_runner_once(args, args.output, "runner");
        std::println("[smoke] RESULT={}", report.expectation_ok ? "PASS" : "FAIL");
        return report.expectation_ok ? 0 : 1;
    }
    const bool expect_cancelled = args.cancel_after_ms >= 0;
    const auto report = run_once(session, args, args.output, args.cancel_after_ms, expect_cancelled, "single");
    std::println("[smoke] RESULT={}", report.expectation_ok ? "PASS" : "FAIL");
    return report.expectation_ok ? 0 : 1;
}

struct RealtimeArgs {
    std::string root, model, workspace, device = "cpu", fp16 = "auto", f0 = "rmvpe", index;
    double block_ms = 250.0;
    float index_rate = 0.0F;
    int pitch = 0;
    int seconds = 3;
    bool no_device = false;
    bool skip_model = false;
};

int run_realtime(int argc, char** argv) {
    RealtimeArgs args;
    for (int i = 0; i < argc; ++i) {
        const std::string_view key(argv[i]);
        const auto value = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + std::string(key));
            return argv[++i];
        };
        if (key == "--root") args.root = value();
        else if (key == "--model") args.model = value();
        else if (key == "--workspace") args.workspace = value();
        else if (key == "--device") args.device = value();
        else if (key == "--fp16") args.fp16 = value();
        else if (key == "--f0") args.f0 = value();
        else if (key == "--index") args.index = value();
        else if (key == "--index-rate") args.index_rate = std::stof(value());
        else if (key == "--pitch") args.pitch = std::stoi(value());
        else if (key == "--seconds") args.seconds = std::stoi(value());
        else if (key == "--block-ms") args.block_ms = std::stod(value());
        else if (key == "--no-device") args.no_device = true;
        else if (key == "--skip-model") args.skip_model = true;
        else { std::println(stderr, "unknown realtime option: {}", key); usage(); return 2; }
    }
    if (args.root.empty() || args.model.empty() || args.workspace.empty()) {
        std::println(stderr, "realtime requires --root --model --workspace");
        usage();
        return 2;
    }
    const bool auto_mode = args.device == "auto";
    const bool cuda_mode = args.device == "cuda";
    if (args.device != "cpu" && !auto_mode && !cuda_mode) {
        std::println(stderr, "unsupported realtime --device (cpu|auto|cuda): {}", args.device);
        return 2;
    }
    std::error_code error;
    std::filesystem::create_directories(std::filesystem::path(args.workspace), error);
    const auto prefix_path = (std::filesystem::path(args.workspace) / "realtime_selftest").u8string();
    const std::string prefix(prefix_path.begin(), prefix_path.end());
    // Process-local environment consumed by the existing selftest orchestration.
    _putenv_s("VOC_REALTIME_SELFTEST_OUT", prefix.c_str());
    const std::string seconds = std::to_string(args.seconds);
    _putenv_s("VOC_REALTIME_SELFTEST_SECONDS", seconds.c_str());
    _putenv_s("VOC_REALTIME_NO_DEVICE", args.no_device ? "1" : "");
    _putenv_s("VOC_REALTIME_SKIP_MODEL", args.skip_model ? "1" : "");
    _putenv_s("VOC_REALTIME_NO_CUDA_GRAPH", "");
    voc::audio::RealtimeHostConfig config;
    config.rvc_root = args.root;
    config.model_path = args.model;
    config.index_path = args.index;
    config.host_api = "WASAPI";
    config.pitch = args.pitch;
    config.index_rate = args.index_rate;
    config.f0_method = args.f0 == "pm" ? 1 : (args.f0 == "fcpe" ? 2 : 0);
    config.block_ms = args.block_ms;
    config.crossfade_ms = 50.0;
    config.extra_ms = 2500.0;
    config.use_cuda = cuda_mode;
    config.automatic_device = auto_mode;
    config.use_directml_features = false;
    config.device_index = 0;
    config.fp16_mode = args.fp16;
    config.use_cuda_graphs = true;
    std::println("[smoke] rvc realtime selftest: device={} (use_cuda={} automatic={}) fp16={} f0={} block_ms={} no_device={} skip_model={} workspace={}",
                 args.device, config.use_cuda, config.automatic_device, args.fp16, args.f0, args.block_ms,
                 args.no_device, args.skip_model, args.workspace);
    std::fflush(stdout);
    const int result = voc::audio::run_realtime_selftest(config, args.workspace);
    std::println("[smoke] realtime exit_code={}", result);
    return result;
}

int run_model_tools(int argc, char** argv) {
    if (argc < 2) {
        usage();
        return 2;
    }
    const std::string action(argv[0]);
    std::vector<std::string> positional;
    double alpha = 0.5;
    bool force = false;
    bool cancel = false, cancel_during_write = false, cancel_after_write = false;
    bool half = true;
    std::string version;
    std::string sr;
    int f0 = -1;
    for (int i = 1; i < argc; ++i) {
        const std::string_view key(argv[i]);
        if (key == "--force") { force = true; continue; }
        if (key == "--cancel") { cancel = true; continue; }
        if (key == "--cancel-during-write") { cancel_during_write = true; continue; }
        if (key == "--cancel-after-write") { cancel_after_write = true; continue; }
        if (key == "--no-half") { half = false; continue; }
        if (key == "--alpha") {
            if (i + 1 >= argc) { std::println(stderr, "missing value for --alpha"); return 2; }
            alpha = std::stod(argv[++i]);
            continue;
        }
        if (key == "--version") {
            if (i + 1 >= argc) { std::println(stderr, "missing value for --version"); return 2; }
            version = argv[++i];
            continue;
        }
        if (key == "--sr") {
            if (i + 1 >= argc) { std::println(stderr, "missing value for --sr"); return 2; }
            sr = argv[++i];
            continue;
        }
        if (key == "--f0") {
            if (i + 1 >= argc) { std::println(stderr, "missing value for --f0"); return 2; }
            f0 = std::stoi(argv[++i]);
            continue;
        }
        if (key.starts_with("--")) {
            std::println(stderr, "unknown modeltools option: {}", key);
            return 2;
        }
        positional.push_back(std::string(argv[i]));
    }
    if (action == "inspect") {
        if (positional.size() != 1) {
            std::println(stderr, "modeltools inspect requires <model.pth>");
            return 2;
        }
        const auto info = voc::inspect_rvc_model_speakers(positional[0]);
        if (!info) {
            std::println("[mt] inspect ok=false error=\"{}\" model=\"{}\"", info.error(), positional[0]);
            return 1;
        }
        std::println("[mt] inspect ok=true model=\"{}\" speaker_count={} declared_speakers={}", positional[0],
                     info->speaker_count, info->speakers.size());
        for (const auto& entry : info->speakers) {
            std::println("[mt] speaker id={} name=\"{}\"", entry.id, entry.name);
        }
        return 0;
    }
    voc::RvcModelToolOptions options;
    if (action == "show-info") {
        options.kind = voc::RvcModelToolKind::ShowInfo;
        if (positional.size() != 1) { std::println(stderr, "show-info requires <model.pth>"); return 2; }
        options.model_a = positional[0];
    } else if (action == "merge") {
        options.kind = voc::RvcModelToolKind::Merge;
        if (positional.size() != 3) { std::println(stderr, "merge requires <a.pth> <b.pth> <out.pth>"); return 2; }
        options.model_a = positional[0];
        options.model_b = positional[1];
        options.output = positional[2];
        options.alpha = alpha;
        options.force = force;
    } else if (action == "extract-small") {
        options.kind = voc::RvcModelToolKind::ExtractSmall;
        if (positional.size() != 2) { std::println(stderr, "extract-small requires <source.pth> <out.pth>"); return 2; }
        options.model_a = positional[0];
        options.output = positional[1];
        options.force = force;
        options.half = half;
        options.version = version;
        options.sr = sr;
        options.f0 = f0;
    } else if (action == "change-info") {
        options.kind = voc::RvcModelToolKind::ChangeInfo;
        if (positional.size() != 3) { std::println(stderr, "change-info requires <source.pth> <out.pth> <info>"); return 2; }
        options.model_a = positional[0];
        options.output = positional[1];
        options.info = positional[2];
        options.force = force;
    } else {
        std::println(stderr, "unknown modeltools action: {}", action);
        usage();
        return 2;
    }
    const std::string tool_name = voc::model_tool_name(options.kind);
    std::println("[mt] runner action={} tool=\"{}\" model_a=\"{}\" model_b=\"{}\" output=\"{}\" alpha={:.3f} force={} half={}", action,
                 tool_name, options.model_a, options.model_b, options.output, alpha, force, half);
    std::fflush(stdout);
    voc::RvcModelToolRunner tool_runner;
    if (!tool_runner.start(options)) {
        std::println(stderr, "[mt] RvcModelToolRunner::start returned false");
        return 1;
    }
    if (cancel) tool_runner.cancel();
    bool cancel_sent = false;
    if (cancel_during_write || cancel_after_write) {
        const auto output = std::filesystem::path(options.output);
        const auto parent = output.has_parent_path() ? output.parent_path() : std::filesystem::path(".");
        while (tool_runner.running()) {
            if (cancel_during_write) {
                for (const auto& entry : std::filesystem::directory_iterator(parent)) {
                    if (entry.path().filename().native().starts_with(L".rvc-model-")) cancel_sent = true;
                }
            } else cancel_sent = std::filesystem::is_regular_file(output);
            if (cancel_sent) {
                tool_runner.cancel();
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    while (tool_runner.running()) {
        for (const auto& line : tool_runner.drain_lines()) {
            std::println("[mt][L{}] {}", line.level, line.text);
        }
        voc::RvcProgress progress;
        if (tool_runner.take_progress(progress)) {
            std::println("[mt][progress {:.2f}] {}", static_cast<double>(progress.fraction), progress.stage);
        }
        std::fflush(stdout);
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    for (const auto& line : tool_runner.drain_lines()) {
        std::println("[mt][L{}] {}", line.level, line.text);
    }
    voc::RvcProgress progress;
    if (tool_runner.take_progress(progress)) {
        std::println("[mt][progress {:.2f}] {}", static_cast<double>(progress.fraction), progress.stage);
    }
    voc::RvcModelToolOutcome outcome;
    if (!tool_runner.take_outcome(outcome)) {
        std::println(stderr, "[mt] no RvcModelToolOutcome published");
        return 1;
    }
    std::string summary = outcome.summary;
    std::ranges::replace(summary, '\n', '|');
    std::ranges::replace(summary, '\r', ' ');
    const auto bytes = outcome.out_path.empty() ? 0 : file_bytes(outcome.out_path);
    std::println("[mt] outcome action={} ok={} cancelled={} error=\"{}\" out_path=\"{}\" out_bytes={} elapsed_seconds={:.3f} summary=\"{}\"", action,
                 outcome.ok, outcome.cancelled, outcome.error, outcome.out_path, bytes, outcome.elapsed_seconds, summary);
    std::fflush(stdout);
    if ((cancel_during_write || cancel_after_write) && !cancel_sent) return 1;
    if (cancel || cancel_during_write) {
        const bool cancelled = outcome.cancelled && !outcome.ok && outcome.out_path.empty();
        std::println("[mt] RESULT={}", cancelled ? "PASS" : "FAIL");
        return cancelled ? 0 : 1;
    }
    bool passed = outcome.ok && !outcome.cancelled;
    if (passed && options.kind != voc::RvcModelToolKind::ShowInfo) {
        passed = passed && !outcome.out_path.empty() && bytes > 0;
    }
    std::println("[mt] RESULT={}", passed ? "PASS" : "FAIL");
    return passed ? 0 : 1;
}

int run_policy() {
    namespace cap = voc::whisper::client::detail;
    namespace aux = voc::inference::auxiliary_detail;
    int failures = 0;
    const auto check = [&failures](const char* name, bool ok) {
        std::println("[policy] {} {}", ok ? "PASS" : "FAIL", name);
        if (!ok) ++failures;
    };
    // Whisper GGML -5: only a positive required count larger than current capacity,
    // within the hard cap and retry budget, may grow the buffer.
    const auto grow_double = cap::plan_token_capacity_retry(8192, 9000, 0);
    check("-5 required 9000 @8192 retry->16384", grow_double.retry && grow_double.next_capacity == 16384 && grow_double.error.empty());
    const auto grow_again = cap::plan_token_capacity_retry(16384, 20000, 1);
    check("-5 required 20000 @16384 retry->32768", grow_again.retry && grow_again.next_capacity == 32768 && grow_again.error.empty());
    const auto grow_jump = cap::plan_token_capacity_retry(8192, 50000, 0);
    check("-5 required 50000 @8192 retry->50000 (max(2x,required))", grow_jump.retry && grow_jump.next_capacity == 50000 && grow_jump.error.empty());
    const auto grow_cap = cap::plan_token_capacity_retry(8192, 400000, 0);
    check("-5 required beyond 262144 rejected", !grow_cap.retry && grow_cap.next_capacity == 0 && !grow_cap.error.empty());
    const auto grow_at_cap = cap::plan_token_capacity_retry(131072, 262144, 2);
    check("-5 required 262144 @131072 retry->262144 (clamped cap)", grow_at_cap.retry && grow_at_cap.next_capacity == 262144 && grow_at_cap.error.empty());
    const auto enough = cap::plan_token_capacity_retry(8192, 8192, 0);
    check("-5 with enough capacity rejected as protocol error", !enough.retry && !enough.error.empty());
    const auto exhausted = cap::plan_token_capacity_retry(8192, 9000, 3);
    check("-5 after 3 growth retries rejected", !exhausted.retry && !exhausted.error.empty());
    const auto nonpositive = cap::plan_token_capacity_retry(8192, 0, 0);
    check("-5 required <= 0 rejected", !nonpositive.retry && !nonpositive.error.empty());
    const auto negative = cap::plan_token_capacity_retry(-1, 9000, 0);
    check("negative capacity/retry state rejected", !negative.retry && !negative.error.empty());

    // Auxiliary ASR: explicit CUDA must never fall back to CPU after plugin loss;
    // automatic mode may; a successful rebuild clears the latched failure.
    check("parse cpu/auto/cuda and reject unknown",
          aux::parse_device_mode("cpu") == aux::DeviceMode::Cpu &&
          aux::parse_device_mode("auto") == aux::DeviceMode::Automatic &&
          aux::parse_device_mode("cuda") == aux::DeviceMode::Cuda &&
          !aux::parse_device_mode("directml").has_value());
    aux::SessionState cpu(aux::DeviceMode::Cpu);
    check("cpu: no plugin desired, fallback flag true, inactive", !cpu.wants_plugin() && cpu.cpu_fallback_allowed() && !cpu.plugin_active());
    aux::SessionState automatic(aux::DeviceMode::Automatic);
    check("auto: wants plugin + fallback allowed", automatic.wants_plugin() && automatic.cpu_fallback_allowed());
    automatic.mark_created();
    check("auto: created marks active", automatic.plugin_active() && automatic.failure().empty());
    automatic.mark_unavailable("plugin failed");
    check("auto: unavailable clears failure, keeps fallback", !automatic.plugin_active() && automatic.failure().empty() && automatic.cpu_fallback_allowed());
    aux::SessionState cuda(aux::DeviceMode::Cuda);
    check("cuda explicit: wants plugin, fallback forbidden", cuda.wants_plugin() && !cuda.cpu_fallback_allowed());
    cuda.mark_created();
    cuda.mark_unavailable("plugin lost");
    check("cuda explicit: loss latches failure and forbids fallback", !cuda.plugin_active() && !cuda.cpu_fallback_allowed() && cuda.failure() == "plugin lost");
    cuda.mark_created();
    check("cuda explicit: rebuilt session clears latched failure", cuda.plugin_active() && cuda.failure().empty());
    cuda.mark_unavailable("");
    check("cuda explicit: empty reason gets default latched text", !cuda.failure().empty());

    std::println("[policy] RESULT={} failures={}", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) { usage(); return 2; }
        const std::string_view command(argv[1]);
        if (command == "convert") return run_convert(argc - 2, argv + 2);
        if (command == "realtime") return run_realtime(argc - 2, argv + 2);
        if (command == "policy") return run_policy();
        if (command == "modeltools") return run_model_tools(argc - 2, argv + 2);
        if (command == "--help" || command == "-h" || command == "help") { usage(); return 0; }
        std::println(stderr, "unknown command: {} (isolated env check: {})", command, environment_flag("PATH"));
        usage();
        return 2;
    } catch (const std::exception& error) {
        std::println(stderr, "[smoke] fatal: {}", error.what());
        return 2;
    }
}
