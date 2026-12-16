module;
#include <cstdio>

module voc.cli;
import std;
import gsv;
import voc.inference.service.rvc;
import voc.workflows.gsv;
import voc.foundation.paths;
import voc.foundation.text;

namespace {
using namespace std::chrono_literals;
using Arguments = std::map<std::string_view, std::string_view>;

std::string read_option(const Arguments& args, std::string_view name, std::string_view fallback = {}) {
    if (const auto it = args.find(name); it != args.end()) return std::string(it->second);
    if (!fallback.empty()) return std::string(fallback);
    throw std::invalid_argument("缺少参数 " + std::string(name));
}

int integer_option(const Arguments& args, std::string_view name, std::string_view fallback, int minimum,
                   int maximum = std::numeric_limits<int>::max()) {
    const std::string text = read_option(args, name, fallback);
    int value = 0;
    const char* end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end || value < minimum || value > maximum)
        throw std::invalid_argument("无效参数 " + std::string(name) + " " + text);
    return value;
}

bool cuda_option(const Arguments& args) {
    const auto device = read_option(args, "--device", "cuda");
    if (device != "cpu" && device != "cuda") throw std::invalid_argument("设备必须是 cpu 或 cuda");
    return device == "cuda";
}

bool matches_training_device(std::string_view actual, bool cuda) {
    if (!cuda) return actual == "cpu";
    if (actual == "cuda") return true;
    if (!actual.starts_with("cuda:")) return false;
    actual.remove_prefix(5);
    return !actual.empty() && actual.find_first_not_of("0123456789") == actual.npos;
}

void wait_for_gsv(voc::GsvSynthesis& app, bool cancel) {
    // CPU v5dev can spend several minutes in a single CFM chunk without a
    // progress event. Allow the same budget as the CPU training self-test.
    const auto timeout = app.settings.cfg.gsv_device == 0 ? 600s : 180s;
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    bool requested = false;
    do {
        app.poll_gsv();
        if (cancel && !requested && app.gsv.active() && app.gsv.progress >= 0.35f) {
            requested = true;
            app.cancel_gsv();
        }
        if (!app.gsv_busy()) break;
        std::this_thread::sleep_for(5ms);
    } while (std::chrono::steady_clock::now() < deadline);
    if (app.gsv_busy()) {
        app.cancel_gsv();
        throw std::runtime_error(std::format("等待 GPT-SoVITS 合成超过 {} 秒", timeout.count()));
    }
    if (cancel && (!requested || app.gsv.phase != voc::GsvState::Phase::Cancelled))
        throw std::runtime_error("合成未得到取消结果 " + app.gsv.error);
    if (!cancel && (!app.gsv.done || !std::filesystem::is_regular_file(voc::to_path(app.gsv.out_path))))
        throw std::runtime_error("GPT-SoVITS 合成失败 " + app.gsv.error);
}

void configure_gsv(voc::GsvSynthesis& app, const Arguments& args, const std::string& output, bool cuda) {
    app.settings.cfg = voc::AppConfig::load();
    app.settings.cfg.gsv_models = read_option(args, "--models");
    if (args.contains("--frontend")) app.settings.cfg.gsv_frontend = read_option(args, "--frontend");
    app.settings.cfg.gsv_ref_wav = read_option(args, "--ref");
    app.settings.cfg.gsv_ref_text = voc::trim_copy(voc::read_text_file(read_option(args, "--ref-text")));
    app.settings.cfg.output_dir = output;
    app.settings.cfg.gsv_gpt_weights.clear();
    app.settings.cfg.gsv_sovits_weights.clear();
    app.settings.cfg.gsv_sovits_base.clear();
    app.settings.cfg.gsv_lang = app.settings.cfg.gsv_ref_lang = "zh";
    app.settings.cfg.gsv_semantic_streaming = false;
    app.settings.cfg.gsv_return_fragment = false;
    app.settings.cfg.gsv_split = "cut5";
    app.settings.cfg.gsv_device = cuda ? 1 : 0;
    app.settings.models = voc::scan_models(app.settings.cfg);
    if (cuda) {
        app.probe_gsv_device();
        const auto deadline = std::chrono::steady_clock::now() + 15s;
        while (!app.gsv_support && std::chrono::steady_clock::now() < deadline) {
            app.poll_gsv();
            std::this_thread::sleep_for(10ms);
        }
        if (!app.gsv_support || !app.gsv_support->infer) throw std::runtime_error("GSV CUDA 合成模块不可用");
    }
}

int check_gsv_cancel(const Arguments& args) {
    voc::WorkspaceSettings settings;
    voc::PreviewPlayer player{settings};
    voc::OutputHistory history{settings, player};
    voc::GsvSynthesis app{settings, history};
    const bool cuda = cuda_option(args);
    const auto output = voc::to_path(read_option(args, "--out"));
    if (std::filesystem::exists(output) && !std::filesystem::is_empty(output))
        throw std::invalid_argument("取消自检需要空输出目录");
    configure_gsv(app, args, voc::wide_to_utf8(output.wstring()), cuda);
    for (int i = 0; i < 12; ++i)
        app.settings.cfg.gsv_text += "欢迎使用声匠。我们正在检查取消之后能否继续使用同一个会话。";
    if (!app.gsv_can_run() || !app.start_gsv()) throw std::runtime_error("无法启动 GSV 取消自检");
    wait_for_gsv(app, true);
    const auto gsv_output = output / "gsv";
    if (std::filesystem::is_directory(gsv_output)) {
        for (const auto& entry : std::filesystem::directory_iterator(gsv_output)) {
            if (entry.path().extension() == ".wav") throw std::runtime_error("取消任务写出了 WAV");
        }
    }
    std::println("[OK] {} 推理阶段取消，未输出 WAV", cuda ? "CUDA" : "CPU");
    app.settings.cfg.gsv_text = "欢迎使用声匠。";
    if (!app.start_gsv()) throw std::runtime_error("无法重新提交 GSV 合成");
    wait_for_gsv(app, false);
    std::println("[OK] 同进程恢复合成 {}", app.gsv.out_path);
    return 0;
}

int check_gsv_training(std::string_view kind, const Arguments& args) {
    using namespace gsv::train;
    TrainingJobOptions options;
    if (kind == "s2-lora") {
        options.kind = TrainingKind::S2Lora;
        options.sovits_base = voc::to_path(read_option(args, "--base"));
        options.lora_rank = 16;
    } else if (kind != "s1") {
        throw std::invalid_argument("训练类型必须是 s1 或 s2-lora");
    }
    options.version = TrainingVersion::Dev;
    options.dataset = voc::to_path(read_option(args, "--dataset"));
    options.frontend = voc::to_path(read_option(args, "--frontend"));
    options.train_models = voc::to_path(read_option(args, "--graphs"));
    options.output = voc::to_path(read_option(args, "--out"));
    if (args.contains("--resume-from")) options.resume_from = voc::to_path(read_option(args, "--resume-from"));
    options.resume = !options.resume_from.empty();
    options.keep_latest = false;
    options.save_weights = integer_option(args, "--save-weights", "0", 0, 1) == 1;
    options.amp = AmpMode::Off;
    options.epochs = integer_option(args, "--epochs", "1", 1);
    options.max_steps = integer_option(args, "--max-steps", "5", 1);
    options.cuda = cuda_option(args);
    if (options.cuda && !voc::query_training_devices(voc::TrainingModel::Gsv).cuda)
        throw std::runtime_error("GSV CUDA 训练模块不可用");
    const auto report = options.output / "train_report.txt";
    if (std::filesystem::exists(report)) throw std::invalid_argument("请为每次验证指定新的训练输出目录");
    const bool resumed = options.resume;
    const bool cuda = options.cuda;
    const bool save_weights = options.save_weights;
    const bool cancel = integer_option(args, "--cancel", "0", 0, 1) == 1;
    voc::TrainingStatus status;
    {
        voc::TrainingJob job;
        job.start(std::move(options), "GSV 训练自检", cuda);
        const auto deadline = std::chrono::steady_clock::now() + 600s;
        bool requested = false;
        while (job.busy() && std::chrono::steady_clock::now() < deadline) {
            for (const auto& event : job.drain()) std::println("{}", event.text);
            if (cancel && !requested && job.snapshot().global_step > 0) {
                job.cancel();
                requested = true;
            }
            std::this_thread::sleep_for(10ms);
        }
        for (const auto& event : job.drain()) std::println("{}", event.text);
        if (job.busy()) {
            job.cancel();
            throw std::runtime_error("等待 GSV 训练完成超时");
        }
        status = job.snapshot();
    }
    if (cancel) {
        if (!status.cancelled || status.global_step <= 0 || !matches_training_device(status.device, cuda))
            throw std::runtime_error("GSV 训练未报告预期的取消、设备和进度");
        std::println("[OK] GSV {} 在 {} 个批次后取消", status.device, status.global_step);
        return 0;
    }
    if (integer_option(args, "--expect-no-update", "0", 0, 1)) {
        if (!status.no_effective_update || status.completed || status.cancelled || status.deliverable ||
            status.effective_updates != 0 || !status.weights.empty() || !matches_training_device(status.device, cuda))
            throw std::runtime_error("GSV 未返回预期的无有效更新终态");
        std::println("[OK] GSV {} {} {}", kind, status.device, status.message);
        return 0;
    }
    if (!status.completed) throw std::runtime_error(status.message);
    if (!matches_training_device(status.device, cuda) || status.global_step <= 0 ||
        status.checkpoint.empty() || !std::filesystem::is_regular_file(voc::to_path(status.checkpoint)))
        throw std::runtime_error("GSV 训练服务未返回实际设备、进度或检查点");
    if (!std::filesystem::is_regular_file(report))
        throw std::runtime_error("训练完成后缺少报告");
    const auto report_path = voc::wide_to_utf8(report.wstring());
    const auto report_text = voc::read_text_file(report_path);
    if (resumed && !report_text.contains("resume_from="))
        throw std::runtime_error("训练报告未记录恢复断点");
    if (save_weights) {
        if (status.weights.empty() || !std::filesystem::is_regular_file(voc::to_path(status.weights)))
            throw std::runtime_error("GSV 训练服务未返回导出权重");
        constexpr std::string_view key = "shared_weights=";
        const auto position = report_text.rfind(key);
        if (position == std::string::npos)
            throw std::runtime_error("训练完成后缺少导出的推理权重");
        const std::string_view tail = std::string_view(report_text).substr(position + key.size());
        const auto weights = voc::trim_copy(tail.substr(0, tail.find('\n')));
        if (weights.empty() || !std::filesystem::is_regular_file(voc::to_path(weights)))
            throw std::runtime_error("训练报告中的导出权重文件不存在");
        std::println("[OK] GSV {} 已导出推理权重 {}", kind, weights);
    }
    std::println("[OK] GSV {} {} {} 步数 {} 检查点 {}", kind, status.device,
                 resumed ? "续跑完成" : "训练完成", status.global_step, status.checkpoint);
    if (args.contains("--infer-out")) {
        voc::WorkspaceSettings settings;
        voc::PreviewPlayer player{settings};
        voc::OutputHistory history{settings, player};
        voc::GsvSynthesis app{settings, history};
        configure_gsv(app, args, read_option(args, "--infer-out"), cuda);
        if (save_weights) {
            if (kind == "s1") app.settings.cfg.gsv_gpt_weights = status.weights;
            else {
                app.settings.cfg.gsv_sovits_weights = status.weights;
                app.settings.cfg.gsv_sovits_base = read_option(args, "--base");
            }
            std::println("使用训练导出权重进行同进程合成 {}", status.weights);
        }
        app.settings.cfg.gsv_text = "欢迎使用声匠。";
        if (!app.gsv_can_run() || !app.start_gsv()) throw std::runtime_error("无法启动训练后的 GSV 合成");
        wait_for_gsv(app, false);
        std::println("[OK] GSV 同进程合成 {}", app.gsv.out_path);
    }
    return 0;
}

int check_rvc_training(const Arguments& args) {
    const bool cuda = cuda_option(args);
    const bool resume = integer_option(args, "--resume", "0", 0, 1) == 1;
    const bool cancel = integer_option(args, "--cancel", "0", 0, 1) == 1;
    const auto devices = voc::query_training_devices(voc::TrainingModel::Rvc);
    if (cuda ? !devices.cuda : !devices.cpu)
        throw std::runtime_error(cuda ? devices.cuda_error : "RVC CPU 训练模块不可用");
    const auto media = read_option(args, "--media");
    const auto root = read_option(args, "--rvc-root");
    const auto output = voc::to_path(read_option(args, "--out"));
    voc::RvcTrainOptions options;
    options.media_path = media;
    options.assets_root = root;
    options.base_model = read_option(args, "--base");
    options.dataset_dir = voc::wide_to_utf8((output / "dataset").wstring());
    options.checkpoint_dir = voc::wide_to_utf8((output / "checkpoints").wstring());
    options.output_model = voc::wide_to_utf8((output / "trained.pth").wstring());
    options.stage = resume ? voc::RvcTrainStage::Model : voc::RvcTrainStage::All;
    options.epochs = integer_option(args, "--epochs", resume ? "2" : "1", 1);
    options.batch_size = 1;
    options.max_segments = 1;
    options.n_process = 1;
    options.use_cuda = cuda;
    options.use_gan = false;
    options.build_index = false;
    options.amp_mode = 2;
    options.save_every_epoch = 1;
    options.save_weights = true;
    // Keep the initial checkpoint so a second invocation can resume it.
    options.resume = true;
    // 旧进程级镜像已移除；显式保持自检原先「不裁剪」的口径（RvcTrainOptions 默认值为 1.0）。
    options.grad_clip = 0.0;
    voc::RvcTrainOutcome outcome;
    std::int64_t step = 0;
    bool requested = false;
    {
        voc::RvcTrainRunner runner;
        if (!runner.start(std::move(options))) throw std::runtime_error("无法启动 RVC 训练");
        const auto deadline = std::chrono::steady_clock::now() + 600s;
        const auto poll = [&] {
            for (const auto& event : runner.drain_lines()) std::println("{}", event.text);
            for (const auto& point : runner.drain_diagnostics().points) step = std::max(step, point.step);
            voc::RvcTrainProgress progress;
            if (runner.take_progress(progress) && cancel && !requested && progress.fraction > 0) {
                requested = true;
                runner.cancel();
            }
        };
        while (runner.running() && std::chrono::steady_clock::now() < deadline) {
            poll();
            std::this_thread::sleep_for(10ms);
        }
        poll();
        if (!runner.take_outcome(outcome)) {
            runner.cancel();
            throw std::runtime_error("等待 RVC 训练完成超时");
        }
    }
    if (cancel) {
        if (!requested || !outcome.cancelled) throw std::runtime_error("RVC 训练未报告预期的取消和进度");
        std::println("[OK] RVC 训练阶段取消");
        return 0;
    }
    if (integer_option(args, "--expect-no-update", "0", 0, 1)) {
        if (!outcome.no_effective_update || outcome.ok || outcome.cancelled || outcome.deliverable ||
            outcome.effective_updates != 0 || !outcome.model_path.empty() || !matches_training_device(outcome.device, cuda))
            throw std::runtime_error("RVC 未返回预期的无有效更新终态");
        std::println("[OK] RVC {} 无有效更新，跳过 {}，未发布模型", outcome.device, outcome.skipped_updates);
        return 0;
    }
    if (!outcome.ok) throw std::runtime_error(outcome.error);
    if (!matches_training_device(outcome.device, cuda) || step != (resume ? 2 : 1) ||
        outcome.effective_updates != 1 || outcome.skipped_updates != 0 || !outcome.deliverable ||
        outcome.dataset_manifest.empty() || outcome.dataset_modified !=
            std::filesystem::last_write_time(voc::to_path(outcome.dataset_manifest)) ||
        !voc::path_exists(outcome.model_path) ||
        !std::filesystem::is_regular_file(voc::to_path(outcome.checkpoint_dir) / std::format("G_{}.pth", step)))
        throw std::runtime_error("RVC 训练服务未返回预期的设备、步数或产物");
    std::println("[OK] RVC {} 步数 {} 本次有效更新 {} 跳过 {} 检查点 {}", outcome.device, step,
                 outcome.effective_updates, outcome.skipped_updates, outcome.checkpoint_dir);
    if (args.contains("--infer-out")) {
        voc::RvcRunner runner;
        voc::RvcOptions conversion;
        conversion.input_wav = media;
        conversion.output_wav = read_option(args, "--infer-out");
        conversion.rvc_root = root;
        conversion.model_path = outcome.model_path;
        conversion.use_cuda = cuda;
        // 自检 --device cuda 是显式 CUDA 请求：必须由真实 CUDA 执行，不允许自动回退到 CPU。
        conversion.automatic_device = false;
        conversion.use_directml = false;
        conversion.index_rate = 0;
        if (!runner.start(std::move(conversion))) throw std::runtime_error("无法启动训练后的 RVC 变声");
        const auto deadline = std::chrono::steady_clock::now() + 180s;
        while (runner.running() && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(20ms);
        bool gpu_conversion = false;
        for (const auto& event : runner.drain_lines()) {
            std::println("{}", event.text);
            gpu_conversion = gpu_conversion || event.text.starts_with("[GPU] 使用运行时模块");
            if (cuda && event.text.starts_with("CUDA 不可用"))
                throw std::runtime_error(event.text);
        }
        voc::RvcOutcome converted;
        if (!runner.take_outcome(converted)) {
            runner.cancel();
            throw std::runtime_error("等待 RVC 变声完成超时");
        }
        if (!converted.ok || !voc::path_exists(converted.out_path)) throw std::runtime_error(converted.error);
        if (cuda && !gpu_conversion) throw std::runtime_error("RVC 变声未调用 CUDA DLL");
        std::println("[OK] RVC 同进程变声 {}", converted.out_path);
    }
    return 0;
}

int check_rvc_duplex(const Arguments& args) {
    voc::audio::RealtimeHostConfig config;
    config.rvc_root = read_option(args, "--rvc-root");
    config.model_path = read_option(args, "--rvc-model");
    if (!voc::path_exists(config.model_path)) throw std::invalid_argument("RVC 模型文件不存在");
    if (args.contains("--input-device")) config.input_device = read_option(args, "--input-device");
    if (args.contains("--output-device")) config.output_device = read_option(args, "--output-device");
    config.use_cuda = cuda_option(args);
    // --device cuda 是显式 CUDA 请求（失败须暴露具体原因），不是 Auto。
    config.automatic_device = false;
    config.use_directml_features = false;
    return voc::audio::run_realtime_device_check(config, read_option(args, "--out"),
                                                 integer_option(args, "--seconds", "8", 1, 120));
}
}

int integration_selftest(std::span<const std::string> args) {
    try {
        const auto action = std::string_view(args.front());
        const auto option_begin = action == "--gsv-train" ? 2u : 1u;
        if (args.size() < option_begin) throw std::invalid_argument("缺少训练类型");
        Arguments options;
        for (std::size_t i = option_begin; i < args.size(); i += 2) {
            if (i + 1 >= args.size() || !args[i].starts_with("--") || args[i + 1].starts_with("--") ||
                !options.emplace(args[i], args[i + 1]).second)
                throw std::invalid_argument("无效自检参数 " + args[i]);
        }
        if (action == "--gsv-cancel") return check_gsv_cancel(options);
        if (action == "--gsv-train") return check_gsv_training(args[1], options);
        if (action == "--rvc-train") return check_rvc_training(options);
        return check_rvc_duplex(options);
    } catch (const std::exception& error) {
        std::println(stderr, "[FAIL] {}", error.what());
        return 1;
    }
}
