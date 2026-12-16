#include <cmath>
import std;
import voc.inference.service.rvc;
import voc.inference.service.rvc.model_tools;
import voc.inference.service.rvc.utilities;
import voc.workflows.conversion;
import voc.workflows.conversion.rvc_conversion_plan;

import voc.foundation.paths;
import voc.foundation.text;

namespace voc {

void RvcConversion::request_rvc_speakers(std::string model) {
    if (model.empty()) {
        rvc_speakers_task_.cancel();
        return;
    }
    rvc_speakers_task_.submit([model = std::move(model)](std::stop_token stop)
        -> std::expected<RvcModelSpeakerInfo, std::string> {
        if (stop.stop_requested()) return std::unexpected("已取消读取模型说话人");
        return inspect_rvc_model_speakers(model);
    });
}

std::optional<std::expected<RvcModelSpeakerInfo, std::string>> RvcConversion::poll_rvc_speakers() {
    auto outcome = rvc_speakers_task_.poll();
    if (!outcome) return std::nullopt;
    if (outcome->first) return std::move(outcome->first);
    try {
        std::rethrow_exception(outcome->second);
    } catch (const std::exception& error) {
        return std::unexpected(std::string(error.what()));
    } catch (...) {
        return std::unexpected(std::string("读取模型说话人失败"));
    }
}

bool RvcInputs::valid() const {
    if (!complete || (!root.empty() && !is_directory(root))) return false;
    if (!prepared_dataset.empty() && !path_exists(rvc_prepared_manifest(prepared_dataset))) return false;
    return std::ranges::all_of(files, [](const auto& path) { return path_exists(path); });
}

bool RvcInputCheck::available(RvcInputs inputs) {
    const bool changed = requested_ != inputs;
    if (changed) {
        requested_ = std::move(inputs);
        valid_ = false;
    } else if (checking_) {
        if (auto done = check_.poll()) {
            valid_ = done->first.value_or(false);
            checking_ = false;
            next_check_ = now_since_start() + 3.0;
        }
    }
    if (changed || (!checking_ && now_since_start() >= next_check_)) {
        checking_ = true;
        check_.submit([snapshot = requested_](std::stop_token) { return snapshot.valid(); });
    }
    return valid_;
}

RvcInputs RvcConversion::inputs() const {
    const auto& cfg = settings.cfg;
    RvcInputs input{cfg.rvc_root, {cfg.rvc_model}};
    input.complete = !cfg.rvc_root.empty();
    if (rvc_inputs.empty()) input.files.push_back(rvc_input);
    if (!cfg.rvc_index.empty()) input.files.push_back(cfg.rvc_index);
    return input;
}

bool RvcConversion::available() {
    return !rvc.running && !rvc_runner.busy() && validation.available(inputs());
}

bool RvcConversion::rvc_can_run() const {
    return !rvc.running && !rvc_runner.busy() && inputs().valid();
}

bool RvcConversion::start_rvc() {
    if (!rvc_can_run()) {
        if (rvc_inputs.empty() && (rvc_input.empty() || !path_exists(rvc_input)))
            settings.feedback.toast("请先选择输入音频（WAV/FLAC/MP3/M4A…）");
        else if (settings.cfg.rvc_root.empty() || !is_directory(settings.cfg.rvc_root))
            settings.feedback.toast("请先选择 RVC 包根目录（含 assets）");
        else if (settings.cfg.rvc_model.empty() || !path_exists(settings.cfg.rvc_model))
            settings.feedback.toast("请先选择 RVC 模型（.pth）");
        else
            settings.feedback.toast("RVC 转换参数不完整");
        return false;
    }

    const std::string rvc_dir = path_join(settings.cfg.output_dir, "rvc");
    ensure_directory(rvc_dir);
    // 单/批量输出路径、格式扩展名、重名后缀与设备/fp16/seed 映射全部由纯计划函数决定。
    workflows::conversion::RvcConversionInputs plan_inputs;
    plan_inputs.input = rvc_input;
    plan_inputs.selected_files = rvc_inputs;
    plan_inputs.recursive = rvc_batch_recursive;
    plan_inputs.overwrite = rvc_batch_overwrite;
    if (const std::string seed = env_utf8("VOC_RVC_SEED"); !seed.empty())
        plan_inputs.seed_override = std::atoll(seed.c_str());
    auto plan = workflows::conversion::plan_rvc_conversion(settings.cfg, rvc_dir, plan_inputs);
    RvcOptions& options = plan.options;
    const bool selected_files = plan.selected_files;
    const bool batch = plan.batch;
    const std::string input_label = plan.input_label;
    const std::string out_path = options.output_wav;

    rvc = RvcState{};
    rvc.running = true;
    rvc.phase = "准备";
    rvc.progress = 0.02F;
    rvc.out_path = out_path;
    rvc.batch = batch;
    settings.log.append_log("--- RVC 变声开始 ---", 1);
    settings.log.append_log("输入：" + input_label, 0);
    settings.log.append_log("模型：" + settings.cfg.rvc_model, 0);
    if (batch) {
        settings.log.append_log("输出目录：" + options.output_dir, 0);
        settings.log.append_log(std::string("批量选项：递归=") + (options.recursive ? "是" : "否") +
                       " · 覆盖已存在=" + (options.overwrite ? "是" : "否"),
                   0);
    } else {
        settings.log.append_log("输出：" + out_path, 0);
    }
    const char *device = options.automatic_device ? "自动"
                         : options.use_directml   ? "DirectML"
                         : options.use_cuda       ? "CUDA"
                                                  : "CPU";
    settings.log.append_audit("RVC 精度请求：" + settings.cfg.rvc_use_fp16 + " · 设备 " + device);
    settings.log.append_audit("RVC 进阶参数：设备编号=" + std::to_string(settings.cfg.rvc_device_index) +
                 " · 切段覆盖 x_pad/x_query/x_center/x_max=" + std::to_string(settings.cfg.rvc_x_pad) + "/" +
                 std::to_string(settings.cfg.rvc_x_query) + "/" + std::to_string(settings.cfg.rvc_x_center) + "/" +
                 std::to_string(settings.cfg.rvc_x_max) + "（-1=自动档）· 种子=" +
                 (options.seed >= 0 ? std::to_string(options.seed) : std::string("不固定")));
    settings.log.append_audit("RVC f0 方法请求：" + options.f0_method);
    if (!rvc_runner.start(std::move(options))) {
        rvc.running = false;
        rvc.failed = true;
        rvc.error = "RVC 工作线程启动失败";
        settings.feedback.toast("RVC 工作线程启动失败");
        return false;
    }
    settings.save_settings();
    if (batch) {
        settings.feedback.set_status("RVC 批量转换中 · " + (selected_files ? input_label : path_filename(rvc_input)));
    } else {
        settings.feedback.set_status("RVC 转换中 · " + path_filename(rvc_input));
    }
    return true;
}

void RvcConversion::cancel_rvc() {
    if (!rvc.running)
        return;
    rvc_runner.cancel();
    rvc.phase = "正在取消…（推理阶段需等当前音频处理完）";
    settings.log.append_log("已请求取消 RVC 转换", 3);
    settings.feedback.set_status("正在取消 RVC 转换");
}

void RvcConversion::poll_rvc() {
    for (const auto &line : rvc_runner.drain_lines()) {
        LogLine l;
        l.text = line.text;
        l.level = line.level;
        l.at = now_since_start();
        rvc.lines.push_back(std::move(l));
        while (rvc.lines.size() > 400)
            rvc.lines.pop_front();
        if (line.level >= 3)
            settings.log.append_log(line.text, line.level);
    }

    if (RvcProgress progress; rvc_runner.take_progress(progress)) {
        rvc.progress = progress.fraction;
        rvc.phase = progress.stage;
    }

    if (RvcOutcome outcome; rvc_runner.take_outcome(outcome)) {
        if (!outcome.device.empty())
            settings.log.append_audit("RVC 实际执行设备：" + outcome.device);
        rvc.running = false;
        rvc.elapsed_seconds = outcome.elapsed_seconds;
        rvc.batch = outcome.batch;
        rvc.batch_total = outcome.batch_total;
        rvc.batch_ok = outcome.batch_ok;
        rvc.batch_skipped = outcome.batch_skipped;
        rvc.batch_failed = outcome.batch_failed;
        // R17：成功产物先登记（绝对路径 + 模块 + 任务来源），再触发目录扫描；
        // 后台重扫同步自定义目录和递归子目录中的产物。
        if (!outcome.out_paths.empty())
            history.register_results(outcome.out_paths, "rvc", outcome.batch ? "RVC 批量转换" : "RVC 转换");
        else if (!outcome.out_path.empty())
            history.register_results({outcome.out_path}, "rvc", "RVC 转换");
        rvc.batch_outputs = std::move(outcome.out_paths);
        rvc.batch_failures = outcome.failures;
        rvc.out_path = outcome.out_path;
        rvc.audio_seconds = outcome.audio_seconds;
        if (!rvc.out_path.empty()) {
            history.select_result(rvc.out_path);
        }
        if (outcome.cancelled) {
            rvc.phase = "已取消";
            rvc.summary = "RVC 转换已取消";
            if (outcome.batch_total > 0) {
                const int processed = outcome.batch_ok + outcome.batch_failed + outcome.batch_skipped;
                rvc.progress = static_cast<float>(processed) / outcome.batch_total;
                rvc.summary = std::format("批量转换已取消 · 已处理 {} / {} · 成功 {} · 跳过 {} · 失败 {}",
                                          processed, outcome.batch_total, outcome.batch_ok,
                                          outcome.batch_skipped, outcome.batch_failed);
            }
            settings.feedback.toast(rvc.summary);
            settings.log.append_log(rvc.summary, 3);
            return;
        }
        if (!outcome.ok) {
            rvc.failed = true;
            rvc.phase = "失败";
            if (outcome.batch) {
                const int processed = outcome.batch_ok + outcome.batch_failed + outcome.batch_skipped;
                rvc.progress =
                    outcome.batch_total > 0 ? static_cast<float>(processed) / outcome.batch_total : 0.0F;
                char line[256];
                std::snprintf(line, sizeof(line),
                              "批量转换部分失败：成功 %d，跳过 %d，失败 %d（共 %d 个文件，明细见日志）",
                              outcome.batch_ok, outcome.batch_skipped, outcome.batch_failed,
                              outcome.batch_total);
                rvc.summary = line;
                rvc.error = line;
                settings.feedback.toast("RVC 批量转换部分失败（详见日志）");
                settings.log.append_log(line, 4);
                for (const auto &failure : outcome.failures)
                    settings.log.append_log("  " + failure, 4);
            } else {
                rvc.progress = 0.0F;
                rvc.error = outcome.error.empty() ? "未知错误" : outcome.error;
                settings.feedback.toast("RVC 转换失败：" + rvc.error);
                settings.log.append_log("RVC 转换失败：" + rvc.error, 4);
            }
            return;
        }
        rvc.done = true;
        rvc.failed = false;
        rvc.progress = 1.0F;
        rvc.phase = "完成";
        if (outcome.batch) {
            char line[256];
            std::snprintf(line, sizeof(line), "RVC 批量完成 · 成功 %d，跳过 %d，失败 %d（共 %d 个文件）",
                          outcome.batch_ok, outcome.batch_skipped, outcome.batch_failed, outcome.batch_total);
            rvc.summary = line;
            settings.feedback.toast(line);
            settings.log.append_log(line, outcome.batch_failed > 0 ? 4 : 5);
            for (const auto &failure : outcome.failures)
                settings.log.append_log("  " + failure, 4);
        } else {
            char line[192];
            std::snprintf(line, sizeof(line), "RVC 完成 · %.1f 秒音频 · 用时 %s",
                          static_cast<double>(outcome.audio_seconds),
                          format_clock(outcome.elapsed_seconds).c_str());
            settings.feedback.toast(line);
            settings.log.append_log(line, 5);
        }
    }
}

void RvcConversion::probe_rvc_output_formats() {
    // 对 flac/mp3/m4a 各试写 0.05s 静音，报告本机 MF 编码器能力。
    // 纯只读探测（临时文件由 backend/models/torch/rvc/common 实现自行清理），不加载模型、不进入后台线程。
    const auto probe = probe_rvc_encoders();
    settings.log.append_log("--- 输出格式编码器探测（Media Foundation；WAV 为纯 C++ 不依赖 MF）---", 1);
    int available = 0;
    for (const auto &entry : probe) {
        settings.log.append_log("  " + entry.format + "：" + (entry.available ? "可用" : "不可用") + " · " + entry.detail,
                   entry.available ? 0 : 3);
        if (entry.available)
            ++available;
    }
    settings.log.append_audit("输出格式探测：可用 " + std::to_string(available) + "/" + std::to_string(probe.size()) + "（" +
                 (probe.empty() ? std::string("无数据") : probe.front().format) + "…）");
    settings.feedback.toast(available > 0 ? "编码器探测完成：本机有可用压缩格式（明细见运行日志）"
                        : "本机 Media Foundation 无可用 FLAC/MP3/M4A 编码器（可用 WAV）");
}

} // namespace voc
