#include <cmath>
import std;
import voc.inference.service.rvc;
import voc.workflows;
import voc.workflows.conversion.realtime_config;
import voc.inference.service.rvc.utilities;

import voc.foundation.paths;
import voc.foundation.text;

namespace voc {

// ---------------------------------------------------------------------------
// RVC 实时变声（WASAPI 设备链路 + backend/models/torch/rvc/common RealtimeEngine + TorchGate）
// 状态机：start_realtime() 起 worker 线程（加载模型/打开设备/推理循环）；
//         poll_realtime() 每帧把主机统计镜像到 realtime，并把可热更新参数推回主机；
//         stop_realtime() 请求停止并 join（阻塞约 0.1~0.5 s，官方 stop_stream 同口径）。
// ---------------------------------------------------------------------------

bool App::realtime_can_run() const {
    if (starting_realtime_ || stopping_realtime_ || realtime_host.busy())
        return false;
    const std::string model = cfg.rt_model.empty() ? cfg.rvc_model : cfg.rt_model;
    if (cfg.rvc_root.empty() || !is_directory(cfg.rvc_root))
        return false;
    if (model.empty() || !path_exists(model))
        return false;
    if (!cfg.rt_index.empty() && !path_exists(cfg.rt_index))
        return false;
    return true;
}

audio::RealtimeHostConfig App::make_realtime_config() const {
    // 配置映射在纯模块中（可在无音频设备/无 GPU 的 CLI 测试）；自动设备查询延迟到需要时执行。
    return workflows::conversion::make_realtime_config(cfg, [] { return select_rvc_cuda_device(); });
}

int App::run_realtime_selftest() const {
    return audio::run_realtime_selftest(make_realtime_config(), cfg.root);
}

bool App::start_realtime() {
    if (!realtime_can_run()) {
        const std::string model = cfg.rt_model.empty() ? cfg.rvc_model : cfg.rt_model;
        if (cfg.rvc_root.empty() || !is_directory(cfg.rvc_root))
            toast("请先设置 RVC 包根目录（含 assets/hubert_base、assets/rmvpe）");
        else if (model.empty() || !path_exists(model))
            toast("请先选择实时变声 RVC 模型（.pth）");
        else
            toast("实时变声参数不完整");
        return false;
    }
    const audio::RealtimeHostConfig config = make_realtime_config();
    realtime = RealtimeState{};
    realtime.running = true;
    realtime.loading = true;
    realtime.phase = "启动中：加载模型 / 打开音频设备";
    realtime_failure_logged_ = false;
    ensure_directory(cfg.output_dir);
    append_log("--- RVC 实时变声开始 ---", 1);
    append_log("模型：" + config.model_path, 0);
    append_log("输入设备：" +
                   (config.input_device.empty() ? std::string("系统默认录音设备") : config.input_device),
               0);
    append_log("输出设备：" +
                   (config.output_device.empty() ? std::string("系统默认播放设备") : config.output_device),
               0);
    const char *f0 = config.f0_method == 1 ? "pm" : (config.f0_method == 2 ? "fcpe" : "rmvpe");
    append_audit("RVC 实时：WASAPI " + std::string(config.wasapi_exclusive ? "独占" : "共享") +
                 " · 采样率类型=" + (config.use_model_sample_rate ? "模型" : "设备") +
                 " · 块=" + std::to_string(static_cast<int>(config.block_ms + 0.5)) + "ms" +
                 " · 交叉淡化=" + std::to_string(static_cast<int>(config.crossfade_ms + 0.5)) + "ms" +
                 " · extra=" + std::to_string(static_cast<int>(config.extra_ms)) + "ms" + " · f0=" + f0 +
                 " · 降噪 I/O=" + std::string(config.input_denoise ? "开" : "关") + "/" +
                 std::string(config.output_denoise ? "开" : "关") +
                 " · 模式=" + (config.mode == 1 ? "输入监听" : "输出变声"));
    starting_realtime_ = true;
    realtime_command_.submit(
        [this, config](std::stop_token stop) { return !stop.stop_requested() && realtime_host.start(config); });
    set_status("RVC 实时变声启动中…");
    return true;
}

void App::stop_realtime() {
    if (stopping_realtime_)
        return;
    if (!starting_realtime_ && !realtime_host.busy()) {
        realtime.running = false;
        realtime.loading = false;
        realtime.ready = false;
        if (realtime.phase != "失败")
            realtime.phase = "已停止";
        return;
    }
    realtime.phase = "正在停止…";
    set_status("正在停止实时变声…");
    stopping_realtime_ = true;
    starting_realtime_ = false;
    realtime_command_.submit([this](std::stop_token) {
        realtime_host.stop();
        return true;
    });
}

void App::poll_realtime() {
    if (starting_realtime_) {
        auto done = realtime_command_.poll();
        if (!done)
            return;
        starting_realtime_ = false;
        if (!done->first.value_or(false)) {
            // RealtimeHost::start 的同步失败原因（例如显式 CUDA 的 GPU 插件缺失/启动失败）保存在宿主统计中。
            const audio::RealtimeHostStats stats = realtime_host.stats();
            realtime = {};
            realtime.failed = true;
            realtime.phase = "失败";
            realtime.error = stats.error.empty() ? std::string("实时主机启动失败") : stats.error;
            toast(realtime.error);
            return;
        }
        append_audit(std::string("RVC 实时宿主：") +
                     (realtime_host.using_gpu_backend() ? "GPU 运行时模块" : "CPU"));
    }
    if (stopping_realtime_) {
        if (auto done = realtime_command_.poll()) {
            stopping_realtime_ = false;
            realtime = {};
            realtime.phase = done->first ? "已停止" : "停止失败";
            toast("实时变声" + realtime.phase);
        }
        return;
    }
    const audio::RealtimeHostStats stats = realtime_host.stats();
    realtime.running = realtime_host.busy();
    realtime.loading = stats.loading;
    realtime.ready = stats.ready;
    realtime.failed = stats.failed;
    realtime.phase = stats.status;
    realtime.error = stats.error;
    realtime.input_device = stats.input_device;
    realtime.output_device = stats.output_device;
    realtime.device_label = stats.device_label;
    // 主机未启动时 stats 里是空串：用配置口径回填，避免右卡「模式」行空白
    realtime.f0_name =
        stats.f0_name.empty()
            ? std::string(cfg.rt_f0_method == 1 ? "pm" : (cfg.rt_f0_method == 2 ? "fcpe" : "rmvpe"))
            : stats.f0_name;
    realtime.mode_name =
        stats.mode_name.empty() ? std::string(cfg.rt_mode == 1 ? "输入监听" : "输出变声") : stats.mode_name;
    realtime.index_path = stats.index_path;
    realtime.sample_rate = stats.sample_rate;
    realtime.block_frames = stats.block_frames;
    realtime.buffer_frames = stats.buffer_frames;
    realtime.exclusive = stats.exclusive;
    realtime.cuda = stats.cuda;
    realtime.fp16 = stats.fp16;
    realtime.cuda_graphs = stats.cuda_graphs;
    realtime.captured_blocks = stats.captured_blocks;
    realtime.processed_blocks = stats.processed_blocks;
    realtime.rendered_blocks = stats.rendered_blocks;
    realtime.dropped_blocks = stats.dropped_blocks;
    realtime.underrun_blocks = stats.underrun_blocks;
    realtime.last_infer_ms = stats.last_infer_ms;
    realtime.avg_infer_ms = stats.avg_infer_ms;
    realtime.max_infer_ms = stats.max_infer_ms;
    realtime.output_latency_ms = stats.output_latency_ms;
    realtime.algo_latency_ms = stats.algo_latency_ms;
    realtime.elapsed_seconds = stats.elapsed_seconds;

    // 可热更新参数（官方事件循环的 hot update：pitch/formant/index_rate/rms_mix/threshold/f0/降噪/模式）
    if (realtime.ready) {
        realtime_host.update_live(workflows::conversion::make_realtime_live_params(cfg));
    }
    if (realtime.failed && !realtime_failure_logged_) {
        realtime_failure_logged_ = true;
        append_log("RVC 实时变声失败：" + stats.error, 4);
        toast("实时变声失败：" + stats.error);
    } else if (!realtime.failed) {
        realtime_failure_logged_ = false;
    }
}

// ---------------------------------------------------------------------------

} // namespace voc
