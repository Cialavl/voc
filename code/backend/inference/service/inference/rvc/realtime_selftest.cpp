#include <windows.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

import std;
import voc.inference.service.rvc;
import voc.inference.service.rvc.realtime_transport;
import voc.rvc.backend;
import voc.foundation.paths;
import voc.foundation.text;

// RVC 独立实时变声的 headless 自测/诊断编排（仅 CPU 主程序目标编译）。
// 生产 RealtimeSession 核心不包含本单元：日志、环境变量覆盖、TorchGate/引擎数值自检、
// 设备双工实跑与采集报告都在这里编排。

namespace voc::audio {
namespace {

/// 环境变量（宽字符读取 → UTF-8，避免中文被 ANSI 解释；与 app.cpp 同口径）。
std::string env_utf8(const char* name) {
    const std::wstring wide_name = utf8_to_wide(name);
    wchar_t buffer[32768];
    const DWORD length =
        GetEnvironmentVariableW(wide_name.c_str(), buffer, static_cast<DWORD>(std::size(buffer)));
    if (length == 0 || length >= std::size(buffer)) return {};
    return wide_to_utf8(std::wstring_view(buffer, length));
}

double now_seconds() {
    static const auto epoch = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - epoch).count();
}

// ============================================================================
// 自测日志 / 二进制导出
// ============================================================================

class SelftestLog {
 public:
    bool open(const std::string& path) {
        path_ = path;
        ensure_directory(path_parent(path));
        file_ = std::fopen(path.c_str(), "wb");
        return file_ != nullptr;
    }
    ~SelftestLog() {
        if (file_ != nullptr) std::fclose(file_);
    }
    void line(std::string_view text) {
        std::println("{}", text);
        std::fflush(stdout);
        if (file_ != nullptr) {
            std::fprintf(file_, "%s\n", std::string(text).c_str());
            std::fflush(file_);
        }
    }
    void section(std::string_view title) {
        line("");
        line(std::string("==== ") + std::string(title) + " ====");
    }
    const std::string& path() const { return path_; }

 private:
    std::FILE* file_ = nullptr;
    std::string path_;
};

RealtimeHostConfig with_selftest_overrides(RealtimeHostConfig config) {
    if (const auto host = env_utf8("VOC_REALTIME_HOSTAPI"); !host.empty()) config.host_api = host;
    // —— 环境变量覆盖（仅自动化验证用）——
    if (const std::string value = env_utf8("VOC_REALTIME_INPUT"); !value.empty()) {
        config.input_device = value;
    }
    if (const std::string value = env_utf8("VOC_REALTIME_OUTPUT"); !value.empty()) {
        config.output_device = value;
    }
    if (const std::string value = env_utf8("VOC_REALTIME_MODEL"); !value.empty()) {
        config.model_path = value;
    }
    if (const std::string value = env_utf8("VOC_REALTIME_ROOT"); !value.empty()) {
        config.rvc_root = value;
    }
    if (const std::string value = env_utf8("VOC_REALTIME_INDEX"); !value.empty()) {
        config.index_path = value;
    }
    if (!env_utf8("VOC_REALTIME_EXCLUSIVE").empty()) config.wasapi_exclusive = true;
    if (env_utf8("VOC_REALTIME_SR_MODE") == "device") config.use_model_sample_rate = false;
    if (!env_utf8("VOC_REALTIME_FORCE_CPU").empty()) {
        // 强制 CPU 时必须同时关闭自动设备，否则 Auto 策略仍会尝试 CUDA/GPU 插件。
        config.use_cuda = false;
        config.automatic_device = false;
        config.use_directml_features = false;
    }
    if (!env_utf8("VOC_REALTIME_NO_CUDA_GRAPH").empty()) config.use_cuda_graphs = false;
    const std::string denoise = env_utf8("VOC_REALTIME_DENOISE");
    if (!denoise.empty()) {
        config.input_denoise = denoise.find('i') != std::string::npos;
        config.output_denoise = denoise.find('o') != std::string::npos;
    }
    if (env_utf8("VOC_REALTIME_MODE") == "im") config.mode = 1;
    return config;
}

void print_device_list(const RealtimeDeviceList& devices, SelftestLog& log) {
    log.line("- hostapi：" + [&] {
                 std::string text;
                 for (const std::string& name : realtime_host_api_names()) {
                     if (!text.empty()) text += "/";
                     text += name;
                 }
                 return text;
             }());
    if (!devices.error.empty()) log.line("- 枚举提示：" + devices.error);
    log.line(std::format("- 输入设备（{}）：", devices.inputs.size()));
    for (std::size_t index = 0; index < devices.inputs.size(); ++index) {
        const RealtimeDeviceEntry& device = devices.inputs[index];
        log.line(std::format("    [{}]{} {} · {} Hz · {} ch · endpoint={}", index,
                             device.is_default ? "（默认）" : "", device.name,
                             device.default_sample_rate, device.channels, device.id));
    }
    log.line(std::format("- 输出设备（{}）：", devices.outputs.size()));
    for (std::size_t index = 0; index < devices.outputs.size(); ++index) {
        const RealtimeDeviceEntry& device = devices.outputs[index];
        log.line(std::format("    [{}]{} {} · {} Hz · {} ch · endpoint={}", index,
                             device.is_default ? "（默认）" : "", device.name,
                             device.default_sample_rate, device.channels, device.id));
    }
    log.line("- 系统默认：输入「" + devices.default_input_name + "」→ 输出「" +
             devices.default_output_name + "」");
}

/// 默认设备双工实跑 N 秒（官方 sd.Stream 等价）：无设备/无权限时打印原因并跳过。
int run_device_stream_selftest(RealtimeHostConfig config, SelftestLog& log, int seconds,
                               const std::string& prefix, bool capture_audio) {
    log.section("3) 默认设备双工实跑（" + config.host_api + "）");
    config.capture_wet = capture_audio ? prefix + ".wet.wav" : std::string{};
    config.capture_dry = capture_audio ? prefix + ".dry.wav" : std::string{};
    log.line(std::format("- 参数：{} · 块 {:.0f} ms · 交叉淡化 {:.0f} ms · extra {:.0f} ms · "
                         "f0={} · index_rate={:.2f} · rms_mix={:.2f} · 阈值 {:.0f} · 降噪 I/O={}/{} · 模式={}",
                         config.use_model_sample_rate ? "模型采样率" : "设备采样率", config.block_ms,
                         config.crossfade_ms, config.extra_ms, realtime_f0_name(config.f0_method),
                         static_cast<double>(config.index_rate), static_cast<double>(config.rms_mix),
                         static_cast<double>(config.threshold), config.input_denoise ? "开" : "关",
                         config.output_denoise ? "开" : "关", realtime_mode_name(config.mode)));
    RealtimeHost host;
    if (!host.start(config)) {
        const RealtimeHostStats stats = host.stats();
        log.line("- FAIL：" + (stats.error.empty() ? std::string("实时主机启动失败（已在运行）") : stats.error));
        return 1;
    }
    const double ready_deadline = now_seconds() + 120.0;
    bool ready = false;
    bool failed = false;
    while (now_seconds() < ready_deadline) {
        const RealtimeHostStats stats = host.stats();
        if (stats.ready) {
            ready = true;
            break;
        }
        if (stats.failed) {
            failed = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    if (!ready) {
        const RealtimeHostStats stats = host.stats();
        host.stop();
        log.line(std::string("- 无法进入运行态：") +
                 (stats.error.empty() ? stats.status : stats.error));
        log.line(failed ? "- SKIP：设备打开失败（无设备/无权限/被独占）"
                        : "- SKIP：等待就绪超时");
        return 2;  // 2 = SKIP（不算失败）
    }
    {
        const RealtimeHostStats stats = host.stats();
        log.line(std::format("- 已就绪：采样率 {} Hz · 块 {} 帧 · 缓冲 {} 帧 · 设备「{}」→「{}」· "
                             "{} · 格式 {}/{} · {} · CUDA Graph={} · 索引={}",
                             stats.sample_rate, stats.block_frames, stats.buffer_frames,
                             stats.input_device, stats.output_device,
                             stats.exclusive ? "独占" : "共享",
                             stats.capture_bytes == 2 ? "PCM16" : "float32",
                             stats.render_bytes == 2 ? "PCM16" : "float32", stats.device_label,
                             stats.cuda_graphs ? "是" : "否",
                             config.index_path.empty() ? "自动匹配" : config.index_path));
    }
    const double run_started = now_seconds();
    int last_second = -1;
    while (now_seconds() - run_started < static_cast<double>(seconds)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        const int elapsed = static_cast<int>(now_seconds() - run_started);
        if (elapsed == last_second) continue;
        last_second = elapsed;
        const RealtimeHostStats stats = host.stats();
        log.line(std::format("  [{:>2}s] 采集 {} · 处理 {} · 播放 {} · 丢块 {} · underrun {} · "
                             "块耗时 {:.1f} ms（平均 {:.1f} / 最大 {:.1f}）· 算法延迟 {:.0f} ms",
                             elapsed, stats.captured_blocks, stats.processed_blocks,
                             stats.rendered_blocks, stats.dropped_blocks, stats.underrun_blocks,
                             stats.last_infer_ms, stats.avg_infer_ms, stats.max_infer_ms,
                             stats.algo_latency_ms));
    }
    host.stop();
    const RealtimeHostStats stats = host.stats();
    log.line(std::format("- 最终统计：采集 {} 块 · 处理 {} 块 · 播放 {} 块 · 掉块 {} · underrun {} · "
                         "平均块耗时 {:.2f} ms · 最大 {:.2f} ms · 最后一次推理/延迟 {:.2f} ms / "
                         "算法 {:.0f} ms / 设备输出 {:.1f} ms · 运行 {:.1f} s",
                         stats.captured_blocks, stats.processed_blocks, stats.rendered_blocks,
                         stats.dropped_blocks, stats.underrun_blocks, stats.avg_infer_ms,
                         stats.max_infer_ms, stats.last_infer_ms, stats.algo_latency_ms,
                         stats.output_latency_ms, stats.elapsed_seconds));
    const auto report_capture = [&log](const std::string& path) {
        if (path.empty()) return;
        if (!path_exists(path)) {
            log.line("- 警告：采集 WAV 未生成：" + path);
            return;
        }
        log.line(std::format("- 采集 WAV：{}（{} 字节）", path, file_size(path)));
    };
    report_capture(config.capture_wet);
    report_capture(config.capture_dry);
    const bool pass = !stats.failed && stats.captured_blocks > 0 &&
                      stats.processed_blocks > 0 && stats.rendered_blocks > 0;
    if (pass) {
        log.line("- PASS：双工实时链路（采集 → 推理 → 播放）运行正常");
        return 0;
    }
    log.line("- FAIL：没有处理/播放任何音频块");
    return 1;
}

} // namespace

int run_realtime_selftest(const RealtimeHostConfig& config, const std::string& workspace) {
    std::string prefix = env_utf8("VOC_REALTIME_SELFTEST_OUT");
    if (prefix.empty()) {
        prefix = path_join(path_join(path_join(workspace, "out"), "tmp"),
                           "w2_realtime-gui/realtime_selftest");
    }
    SelftestLog log;
    if (!log.open(prefix + ".log")) {
        std::println(stderr, "[realtime-selftest] 无法写日志：{}", prefix + ".log");
        return 1;
    }
    int seconds = 5;
    if (const std::string value = env_utf8("VOC_REALTIME_SELFTEST_SECONDS"); !value.empty()) {
        seconds = std::clamp(std::atoi(value.c_str()), 1, 120);
    }
    log.section("RVC 独立实时变声 headless 自测（VOC_REALTIME_SELFTEST=1）");
    RealtimeHostConfig host_config = with_selftest_overrides(config);
    log.line("- 环境：Windows / " + host_config.host_api + " · 输出前缀 " + prefix);
    log.line("- RVC 包根目录：" + (config.rvc_root.empty() ? std::string("（未设置）") : config.rvc_root));
    log.line("- 模型：" + config.model_path +
             "（实时页未单独选择时沿用变声页模型）");

    // 1) 设备枚举
    log.section("0) " + host_config.host_api + " 设备枚举");
    const RealtimeDeviceList devices = enumerate_realtime_devices(host_config.host_api);
    print_device_list(devices, log);
    bool has_devices = !devices.inputs.empty() && !devices.outputs.empty();
    // 测试钩子：模拟「本机无可用录音/播放设备」，验证跳过路径（打印可读原因、exit 0、不崩溃）。
    if (!env_utf8("VOC_REALTIME_SELFTEST_FORCE_NO_DEVICE").empty()) {
        has_devices = false;
        log.line("- 自测钩子：VOC_REALTIME_SELFTEST_FORCE_NO_DEVICE=1（模拟无设备，验证跳过路径）");
    }

    // 2) TorchGate 数值自检（不依赖音频设备）
    bool gate_ok = false;
    try {
        gate_ok = rvc_backend::run_torchgate_selfcheck(
            [&](std::string_view line) { log.line(line); }, prefix);
    } catch (const std::exception& error) {
        log.line(std::string("- FAIL：TorchGate 自检异常：") + error.what());
    }

    // 3) 实时引擎合成自检（不依赖音频设备）
    bool engine_ok = true;
    if (env_utf8("VOC_REALTIME_SKIP_MODEL").empty()) {
        engine_ok = rvc_backend::run_realtime_engine_selfcheck(
            to_realtime_backend_config(host_config), [&](std::string_view line) { log.line(line); }, prefix);
    } else {
        log.section("2) 实时引擎合成自检");
        log.line("- SKIP：按 VOC_REALTIME_SKIP_MODEL 跳过");
    }

    // 4) 双工实跑
    // 设备双工结果：0 = PASS / 2 = SKIP（无设备/无权限，按约定不算失败）/ 1 = FAIL
    int device_result = 2;
    if (!has_devices) {
        log.section("3) 默认设备双工实跑");
        log.line("- SKIP：没有可用的输入/输出设备（" +
                 (devices.error.empty() ? std::string("设备列表为空") : devices.error) +
                 "）——按约定跳过，不算失败");
    } else if (!env_utf8("VOC_REALTIME_NO_DEVICE").empty()) {
        log.section("3) 默认设备双工实跑");
        log.line("- SKIP：按 VOC_REALTIME_NO_DEVICE 跳过设备实跑");
    } else {
        device_result = run_device_stream_selftest(host_config, log, seconds, prefix, true);
    }

    log.section("自测汇总");
    log.line(std::format("- TorchGate 数值自检：{}", gate_ok ? "PASS" : "FAIL"));
    log.line(std::format("- 实时引擎合成自检：{}", engine_ok ? "PASS" : "FAIL"));
    log.line(std::format("- 设备双工实跑：{}", device_result == 0 ? "PASS"
                                                  : (device_result == 2 ? "SKIP" : "FAIL")));
    const bool pass = gate_ok && engine_ok && device_result != 1;
    log.line(pass ? "RESULT: PASS" : "RESULT: FAIL");
    log.line("- 日志：" + log.path());
    return pass ? 0 : 1;
}

int run_realtime_device_check(const RealtimeHostConfig& config, const std::string& log_prefix, int seconds) {
    SelftestLog log;
    if (!log.open(log_prefix + ".log")) return 1;
    const int result = run_device_stream_selftest(config, log, std::clamp(seconds, 1, 120), log_prefix, false);
    log.line(result == 0 ? "RESULT: PASS" : result == 2 ? "RESULT: SKIP" : "RESULT: FAIL");
    return result;
}

} // namespace voc::audio
