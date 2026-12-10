#include "lib/workflows/application.h"
#include "lib/workflows/support.h"
#include "lib/foundation/paths/fsutil.h"
#include "lib/foundation/text/text.h"
#include <algorithm>
#include <cmath>
#include <format>
#include "rvc/core/precision.hpp"
#include "rvc/io/audio_encoder.hpp"

namespace voc {

void App::request_rvc_speakers(std::string model) {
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

std::optional<std::expected<RvcModelSpeakerInfo, std::string>> App::poll_rvc_speakers() {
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

bool App::rvc_can_run() const {
    if (rvc.running || rvc_runner.busy())
        return false;
    if (rvc_inputs.empty() && (rvc_input.empty() || !path_exists(rvc_input)))
        return false;
    if (cfg.rvc_root.empty() || !is_directory(cfg.rvc_root))
        return false;
    if (cfg.rvc_model.empty() || !path_exists(cfg.rvc_model))
        return false;
    if (!cfg.rvc_index.empty() && !path_exists(cfg.rvc_index))
        return false;
    // 索引留空 = 按「模型名 + 说话人」自动匹配 added 索引（官方 infer/cli.py 语义，runner 内实现）
    return true;
}

bool App::start_rvc() {
    if (!rvc_can_run()) {
        if (rvc_inputs.empty() && (rvc_input.empty() || !path_exists(rvc_input)))
            toast("请先选择输入音频（WAV/FLAC/MP3/M4A…）");
        else if (cfg.rvc_root.empty() || !is_directory(cfg.rvc_root))
            toast("请先选择 RVC 包根目录（含 assets）");
        else if (cfg.rvc_model.empty() || !path_exists(cfg.rvc_model))
            toast("请先选择 RVC 模型（.pth）");
        else
            toast("RVC 转换参数不完整");
        return false;
    }

    const std::string rvc_dir = path_join(cfg.output_dir, "rvc");
    ensure_directory(rvc_dir);
    // —— 单文件 / 目录批量：输入是目录时走批处理（模型只加载一次，失败不中断整批）——
    const bool selected_files = !rvc_inputs.empty();
    const bool batch = selected_files || is_directory(rvc_input);
    const auto input_label = selected_files ? std::to_string(rvc_inputs.size()) + " 个文件" : rvc_input;
    std::string out_path;
    RvcOptions options;
    options.input_wav = rvc_input;
    options.input_files = rvc_inputs;
    if (batch) {
        options.batch = true;
        options.output_dir = cfg.rvc_batch_output_dir.empty() ? rvc_dir : cfg.rvc_batch_output_dir;
        options.recursive = !selected_files && rvc_batch_recursive;
        options.overwrite = rvc_batch_overwrite;
    } else {
        std::string stem = path_stem(rvc_input);
        if (stem.empty())
            stem = "rvc";
        // 输出扩展名跟随 AppConfig::rvc_output_format（0/1/2 = WAV 三种位深，3=FLAC，4=MP3，5=M4A）
        const std::string output_ext = cfg.rvc_output_format == 3   ? ".flac"
                                       : cfg.rvc_output_format == 4 ? ".mp3"
                                       : cfg.rvc_output_format == 5 ? ".m4a"
                                                                    : ".wav";
        out_path = path_join(rvc_dir, stem + "_rvc" + output_ext);
        for (int i = 2; path_exists(out_path) && i < 100; ++i)
            out_path = path_join(rvc_dir, stem + "_rvc" + std::to_string(i) + output_ext);
        options.output_wav = out_path;
    }
    options.rvc_root = cfg.rvc_root;
    options.model_path = cfg.rvc_model;
    options.index_path = cfg.rvc_index;
    options.pitch = cfg.rvc_pitch;
    options.index_rate = cfg.rvc_index_rate;
    options.protect = cfg.rvc_protect;
    options.rms_mix = cfg.rvc_rms_mix;
    options.resample_sr = cfg.rvc_resample_sr;
    options.sid = cfg.rvc_sid;
    options.f0_method = cfg.rvc_f0_method == 1 ? "pm" : (cfg.rvc_f0_method == 2 ? "fcpe" : "rmvpe");
    options.output_format = cfg.rvc_output_format;
    options.bitrate_kbps = cfg.rvc_bitrate;
    options.use_cuda = cfg.rvc_device == 1;
    options.automatic_device = cfg.rvc_device == 2;
    options.use_directml = cfg.rvc_device == 3;
    options.device_index = cfg.rvc_device_index;
    // 精度三态（auto/on/off）：实际决策在 runner/lib 内按官方 GPU 规则执行并打 [audit] 行；
    // 不再写旧 bool use_fp16，避免覆盖 auto 语义。
    options.fp16_mode = cfg.rvc_use_fp16;
    // 切段覆盖：-1 = 自动档（lib 按显存/精度分档）；>=1 显式覆盖（对应 CLI --x-pad/--x-query/...）
    options.x_pad = cfg.rvc_x_pad;
    options.x_query = cfg.rvc_x_query;
    options.x_center = cfg.rvc_x_center;
    options.x_max = cfg.rvc_x_max;
    // 复现种子：GUI 持久化值（-1 = 不固定；对齐 CLI --seed，自加参数）；env 钩子仅测试用
    options.seed = cfg.rvc_seed >= 0 ? static_cast<std::int64_t>(cfg.rvc_seed) : -1;
    if (const std::string seed = env_utf8("VOC_RVC_SEED"); !seed.empty())
        options.seed = std::atoll(seed.c_str());
    set_rvc_fp16_preference(cfg.rvc_use_fp16 == "on" && (options.use_cuda || options.automatic_device));

    rvc = RvcState{};
    rvc.running = true;
    rvc.phase = "准备";
    rvc.progress = 0.02F;
    rvc.out_path = out_path;
    rvc.batch = batch;
    append_log("--- RVC 变声开始 ---", 1);
    append_log("输入：" + input_label, 0);
    append_log("模型：" + cfg.rvc_model, 0);
    if (batch) {
        append_log("输出目录：" + options.output_dir, 0);
        append_log(std::string("批量选项：递归=") + (options.recursive ? "是" : "否") +
                       " · 覆盖已存在=" + (options.overwrite ? "是" : "否"),
                   0);
    } else {
        append_log("输出：" + out_path, 0);
    }
    const char *device = options.automatic_device ? "自动"
                         : options.use_directml   ? "DirectML"
                         : options.use_cuda       ? "CUDA"
                                                  : "CPU";
    append_audit("RVC 精度请求：" + cfg.rvc_use_fp16 + " · 设备 " + device);
    append_audit("RVC 进阶参数：设备编号=" + std::to_string(cfg.rvc_device_index) +
                 " · 切段覆盖 x_pad/x_query/x_center/x_max=" + std::to_string(cfg.rvc_x_pad) + "/" +
                 std::to_string(cfg.rvc_x_query) + "/" + std::to_string(cfg.rvc_x_center) + "/" +
                 std::to_string(cfg.rvc_x_max) + "（-1=自动档）· 种子=" +
                 (options.seed >= 0 ? std::to_string(options.seed) : std::string("不固定")));
    append_audit("RVC f0 方法请求：" + options.f0_method);
    if (!rvc_runner.start(std::move(options))) {
        rvc.running = false;
        rvc.failed = true;
        rvc.error = "RVC 工作线程启动失败";
        toast("RVC 工作线程启动失败");
        return false;
    }
    cfg.save();
    if (batch) {
        set_status("RVC 批量转换中 · " + (selected_files ? input_label : path_filename(rvc_input)));
    } else {
        set_status("RVC 转换中 · " + path_filename(rvc_input));
    }
    return true;
}

void App::cancel_rvc() {
    if (!rvc.running)
        return;
    rvc_runner.cancel();
    rvc.phase = "正在取消…（推理阶段需等当前音频处理完）";
    append_log("已请求取消 RVC 转换", 3);
    set_status("正在取消 RVC 转换");
}

void App::poll_rvc() {
    for (const auto &line : rvc_runner.drain_lines()) {
        LogLine l;
        l.text = line.text;
        l.level = line.level;
        l.at = now_since_start();
        rvc.lines.push_back(std::move(l));
        while (rvc.lines.size() > 400)
            rvc.lines.pop_front();
        if (line.level >= 3)
            append_log(line.text, line.level);
    }

    if (RvcProgress progress; rvc_runner.take_progress(progress)) {
        rvc.progress = progress.fraction;
        rvc.phase = progress.stage;
    }

    if (RvcOutcome outcome; rvc_runner.take_outcome(outcome)) {
        rvc.running = false;
        rvc.elapsed_seconds = outcome.elapsed_seconds;
        rvc.batch = outcome.batch;
        rvc.batch_total = outcome.batch_total;
        rvc.batch_ok = outcome.batch_ok;
        rvc.batch_skipped = outcome.batch_skipped;
        rvc.batch_failed = outcome.batch_failed;
        rvc.batch_outputs = std::move(outcome.out_paths);
        rvc.batch_failures = outcome.failures;
        rvc.out_path = outcome.out_path;
        rvc.audio_seconds = outcome.audio_seconds;
        if (!rvc.out_path.empty()) {
            rescan_results();
            select_result(rvc.out_path);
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
            toast(rvc.summary);
            append_log(rvc.summary, 3);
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
                toast("RVC 批量转换部分失败（详见日志）");
                append_log(line, 4);
                for (const auto &failure : outcome.failures)
                    append_log("  " + failure, 4);
            } else {
                rvc.progress = 0.0F;
                rvc.error = outcome.error.empty() ? "未知错误" : outcome.error;
                toast("RVC 转换失败：" + rvc.error);
                append_log("RVC 转换失败：" + rvc.error, 4);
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
            toast(line);
            append_log(line, outcome.batch_failed > 0 ? 4 : 5);
            for (const auto &failure : outcome.failures)
                append_log("  " + failure, 4);
        } else {
            char line[192];
            std::snprintf(line, sizeof(line), "RVC 完成 · %.1f 秒音频 · 用时 %s",
                          static_cast<double>(outcome.audio_seconds),
                          format_clock(outcome.elapsed_seconds).c_str());
            toast(line);
            append_log(line, 5);
        }
    }
}

// ============================================================================
// RVC 模型工具（merge / extract-small）：后台线程 + 日志；产物与 CLI 完全一致
// ============================================================================

bool App::start_rvc_model_tool(RvcModelToolOptions options) {
    if (rvc_tool_runner.busy()) {
        toast("模型工具正在运行，请稍候");
        return false;
    }
    const std::string tool = model_tool_name(options.kind);
    const bool writes_model = options.kind != RvcModelToolKind::ShowInfo;
    if (options.model_a.empty() || !path_exists(options.model_a)) {
        toast(tool + "：请选择模型 A（.pth）");
        return false;
    }
    if (options.kind == RvcModelToolKind::Merge && (options.model_b.empty() || !path_exists(options.model_b))) {
        toast("模型融合：请选择模型 B（.pth）");
        return false;
    }
    if (writes_model && options.output.empty()) {
        toast(tool + "：请选择输出 .pth 路径");
        return false;
    }
    if (writes_model && path_exists(options.output) && !options.force) {
        toast("输出已存在：" + path_filename(options.output) + "（勾选「覆盖已存在文件」后再执行）");
        return false;
    }
    rvc_tool = RvcToolState{};
    rvc_tool.running = true;
    rvc_tool.phase = "准备";
    rvc_tool.progress = 0.02F;
    rvc_tool.out_path = writes_model ? options.output : options.model_a;
    append_log("--- RVC " + tool + " 开始 ---", 1);
    append_log("模型 A：" + options.model_a, 0);
    if (options.kind == RvcModelToolKind::Merge) {
        append_log("模型 B：" + options.model_b, 0);
        char alpha[64];
        std::snprintf(alpha, sizeof(alpha), "alpha=%.3f", options.alpha);
        append_log(alpha, 0);
    } else if (options.kind == RvcModelToolKind::ExtractSmall) {
        append_log("目标：采样率=" + (options.sr.empty() ? "自动" : options.sr) +
                       " · f0=" + (options.f0 < 0 ? "自动" : std::to_string(options.f0)) +
                       " · version=" + (options.version.empty() ? "自动" : options.version),
                   0);
    }
    if (writes_model)
        append_log("输出：" + options.output, 0);
    append_audit("RVC " + tool + "：A=" + path_filename(options.model_a) +
                 (options.kind == RvcModelToolKind::Merge ? " B=" + path_filename(options.model_b) : ""));
    if (!rvc_tool_runner.start(std::move(options))) {
        rvc_tool.running = false;
        rvc_tool.failed = true;
        rvc_tool.error = "模型工具工作线程启动失败";
        toast("模型工具工作线程启动失败");
        return false;
    }
    set_status("RVC " + tool + "中 · " + path_filename(rvc_tool.out_path));
    return true;
}

void App::cancel_rvc_model_tool() {
    if (!rvc_tool.running)
        return;
    rvc_tool_runner.cancel();
    rvc_tool.phase = "正在取消…（写盘阶段不可中断）";
    append_log("已请求取消模型工具", 3);
}

void App::poll_rvc_model_tool() {
    for (const auto &line : rvc_tool_runner.drain_lines()) {
        LogLine l;
        l.text = line.text;
        l.level = line.level;
        l.at = now_since_start();
        rvc_tool.lines.push_back(std::move(l));
        while (rvc_tool.lines.size() > 400)
            rvc_tool.lines.pop_front();
        if (line.level >= 3)
            append_log(line.text, line.level);
    }
    if (RvcProgress progress; rvc_tool_runner.take_progress(progress)) {
        rvc_tool.progress = progress.fraction;
        rvc_tool.phase = progress.stage;
    }
    if (RvcModelToolOutcome outcome; rvc_tool_runner.take_outcome(outcome)) {
        rvc_tool.running = false;
        rvc_tool.elapsed_seconds = outcome.elapsed_seconds;
        if (outcome.cancelled) {
            rvc_tool.phase = "已取消";
            toast("模型工具已取消");
            append_log("模型工具已取消", 3);
            return;
        }
        if (!outcome.ok) {
            rvc_tool.failed = true;
            rvc_tool.error = outcome.error.empty() ? "未知错误" : outcome.error;
            rvc_tool.phase = "失败";
            rvc_tool.progress = 0.0F;
            toast("模型工具失败：" + rvc_tool.error);
            append_log("模型工具失败：" + rvc_tool.error, 4);
            return;
        }
        rvc_tool.done = true;
        rvc_tool.failed = false;
        rvc_tool.progress = 1.0F;
        rvc_tool.phase = "完成";
        rvc_tool.out_path = outcome.out_path;
        rvc_tool.summary = outcome.summary;
        char line[256];
        std::snprintf(line, sizeof(line), "RVC 模型工具完成 · %s · 用时 %s",
                      path_filename(outcome.out_path).c_str(), format_clock(outcome.elapsed_seconds).c_str());
        toast(line);
        append_log(line, 5);
        if (!outcome.summary.empty())
            append_log(outcome.summary, 0);
    }
}

void App::probe_rvc_output_formats() {
    // 与 rvc_cli --probe-formats 完全相同：对 flac/mp3/m4a 各试写 0.05s 静音，报告本机 MF 编码器能力。
    // 纯只读探测（临时文件由 lib/rvc 实现自行清理），不加载模型、不进入后台线程。
    const auto probe = rvc::io::probe_media_foundation_encoders();
    append_log("--- 输出格式编码器探测（Media Foundation；WAV 为纯 C++ 不依赖 MF）---", 1);
    int available = 0;
    for (const auto &entry : probe) {
        append_log("  " + entry.format + "：" + (entry.available ? "可用" : "不可用") + " · " + entry.detail,
                   entry.available ? 0 : 3);
        if (entry.available)
            ++available;
    }
    append_audit("输出格式探测：可用 " + std::to_string(available) + "/" + std::to_string(probe.size()) + "（" +
                 (probe.empty() ? std::string("无数据") : probe.front().format) + "…）");
    toast(available > 0 ? "编码器探测完成：本机有可用压缩格式（明细见运行日志）"
                        : "本机 Media Foundation 无可用 FLAC/MP3/M4A 编码器（可用 WAV）");
}

} // namespace voc
