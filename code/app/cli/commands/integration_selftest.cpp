module;
#include <cstdio>

module voc.cli;
import std;
import gsv;
import voc.inference.service.rvc;
import voc.training.gsv.gpu_client;
import voc.workflows;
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

void wait_for_gsv(voc::App& app, bool cancel) {
    const auto deadline = std::chrono::steady_clock::now() + 180s;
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
        throw std::runtime_error("等待 GPT-SoVITS 合成结束超时");
    }
    if (cancel && (!requested || app.gsv.phase != voc::GsvState::Phase::Cancelled))
        throw std::runtime_error("合成未得到取消结果 " + app.gsv.error);
    if (!cancel && (!app.gsv.done || !std::filesystem::is_regular_file(voc::to_path(app.gsv.out_path))))
        throw std::runtime_error("取消后重新合成失败 " + app.gsv.error);
}

int check_gsv_cancel(const Arguments& args) {
    voc::App app;
    struct StopGpuOnExit {
        voc::App& app;
        ~StopGpuOnExit() { app.stop_gsv_gpu(); }
    } stop_gpu{app};
    app.cfg = voc::AppConfig::load();
    app.cfg.gsv_models = read_option(args, "--models");
    app.cfg.gsv_ref_wav = read_option(args, "--ref");
    app.cfg.gsv_ref_text = voc::trim_copy(voc::read_text_file(read_option(args, "--ref-text")));
    app.cfg.output_dir = read_option(args, "--out");
    app.cfg.gsv_gpt_weights.clear();
    app.cfg.gsv_sovits_weights.clear();
    app.cfg.gsv_sovits_base.clear();
    app.cfg.gsv_lang = app.cfg.gsv_ref_lang = "zh";
    app.cfg.gsv_semantic_streaming = false;
    app.cfg.gsv_return_fragment = false;
    app.cfg.gsv_split = "cut5";
    const bool cuda = cuda_option(args);
    app.cfg.gsv_device = cuda ? 1 : 0;
    const auto output = voc::to_path(app.cfg.output_dir);
    if (std::filesystem::exists(output) && !std::filesystem::is_empty(output))
        throw std::invalid_argument("取消自检需要空输出目录");
    app.models = voc::scan_models(app.cfg);
    if (cuda) {
        app.probe_gsv_device();
        const auto deadline = std::chrono::steady_clock::now() + 15s;
        while (!app.gsv_support && std::chrono::steady_clock::now() < deadline) {
            app.poll_gsv();
            std::this_thread::sleep_for(10ms);
        }
        if (!app.gsv_support || !app.gsv_support->infer) throw std::runtime_error("GSV CUDA 合成模块不可用");
    }
    for (int i = 0; i < 12; ++i)
        app.cfg.gsv_text += "欢迎使用声匠。我们正在检查取消之后能否继续使用同一个会话。";
    if (!app.gsv_can_run() || !app.start_gsv()) throw std::runtime_error("无法启动 GSV 取消自检");
    wait_for_gsv(app, true);
    const auto gsv_output = output / "gsv";
    if (std::filesystem::is_directory(gsv_output)) {
        for (const auto& entry : std::filesystem::directory_iterator(gsv_output)) {
            if (entry.path().extension() == ".wav") throw std::runtime_error("取消任务写出了 WAV");
        }
    }
    std::println("[OK] {} 推理阶段取消，未输出 WAV", cuda ? "CUDA" : "CPU");
    app.cfg.gsv_text = "欢迎使用声匠。";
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
    if (options.cuda && !voc::training::gpu_training_available({}))
        throw std::runtime_error("GSV CUDA 训练模块不可用");
    const auto report = options.output / "train_report.txt";
    if (std::filesystem::exists(report)) throw std::invalid_argument("请为每次验证指定新的训练输出目录");
    const bool resumed = options.resume;
    const bool cuda = options.cuda;
    const bool save_weights = options.save_weights;
    voc::TrainingJob job;
    job.start(std::move(options), "GSV 训练自检", cuda);
    const auto deadline = std::chrono::steady_clock::now() + 600s;
    while (job.busy() && std::chrono::steady_clock::now() < deadline) {
        for (const auto& event : job.drain()) std::println("{}", event.text);
        std::this_thread::sleep_for(100ms);
    }
    for (const auto& event : job.drain()) std::println("{}", event.text);
    if (job.busy()) {
        job.cancel();
        throw std::runtime_error("等待 GSV 训练完成超时");
    }
    const auto status = job.snapshot();
    if (!status.completed) throw std::runtime_error(status.message);
    if (!std::filesystem::is_regular_file(report))
        throw std::runtime_error("训练完成后缺少报告");
    const auto report_path = voc::wide_to_utf8(report.wstring());
    const auto report_text = voc::read_text_file(report_path);
    if (resumed && !report_text.contains("resume_from="))
        throw std::runtime_error("训练报告未记录恢复断点");
    if (save_weights) {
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
    std::println("[OK] GSV {} {} {}", kind, resumed ? "续跑完成" : "训练完成", report_path);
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
        return check_rvc_duplex(options);
    } catch (const std::exception& error) {
        std::println(stderr, "[FAIL] {}", error.what());
        return 1;
    }
}
