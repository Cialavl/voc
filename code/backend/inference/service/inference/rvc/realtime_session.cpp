import std;
import voc.inference.service.rvc;
import voc.inference.service.rvc.realtime_capture;
import voc.inference.service.rvc.realtime_transport;
import voc.rvc.backend;
import voc.tasks.job;

namespace voc::audio {
namespace {

constexpr int kQueueWaitMs = 200;          // 推理线程一轮最多等一个采集块

} // namespace

// 实时会话核心：模型/引擎由推理后端提供，设备/流由 RealtimeTransport 适配，
// 线程/取消/终态由 tasks::Job 管理。本单元不包含 WASAPI 细节或自测/日志编排。
struct RealtimeSession::Impl {
    mutable std::mutex mutex;
    RealtimeHostStats snapshot;
    std::mutex control_mutex;
    std::mutex wait_mutex;
    std::condition_variable wait_cv;
    std::thread::id worker_id{};
    bool worker_id_known = false;

    // 可热更新参数（官方事件循环：pitch/formant/index_rate/rms_mix/threshold/f0/降噪/模式）
    std::atomic<int> live_pitch{0};
    std::atomic<float> live_formant{0.0F};
    std::atomic<float> live_index_rate{0.0F};
    std::atomic<float> live_rms_mix{0.0F};
    std::atomic<float> live_threshold{-60.0F};
    std::atomic<int> live_f0{0};
    std::atomic<bool> live_i_denoise{false};
    std::atomic<bool> live_o_denoise{false};
    std::atomic<int> live_mode{0};

    // 声明在最后：析构先取消并汇合 worker，再释放上面的同步与参数状态。
    tasks::Job<std::monostate> job;

    Impl() {
        job.set_completion_signal([this]() noexcept {
            std::lock_guard lock(wait_mutex);
            wait_cv.notify_all();
        });
    }
    ~Impl() { stop(); }

    bool start(const RealtimeHostConfig& config);
    void stop();
    void update_live(const RealtimeLiveParams& params);
    RealtimeHostStats stats() const;
    void publish(const RealtimeHostStats& stats);
    void run(RealtimeHostConfig config, std::stop_token token);
};

void RealtimeSession::Impl::publish(const RealtimeHostStats& stats) {
    const std::scoped_lock lock(mutex);
    snapshot = stats;
}

bool RealtimeSession::Impl::start(const RealtimeHostConfig& config) {
    std::lock_guard control(control_mutex);
    if (job.running()) return false;
    {
        const std::scoped_lock lock(mutex);
        snapshot = RealtimeHostStats{};
        snapshot.loading = true;
        snapshot.status = "准备启动";
        snapshot.exclusive = config.wasapi_exclusive;
        snapshot.f0_name = std::string(realtime_f0_name(config.f0_method));
        snapshot.mode_name = std::string(realtime_mode_name(config.mode));
    }
    live_pitch.store(config.pitch);
    live_formant.store(config.formant);
    live_index_rate.store(config.index_rate);
    live_rms_mix.store(config.rms_mix);
    live_threshold.store(config.threshold);
    live_f0.store(config.f0_method);
    live_i_denoise.store(config.input_denoise);
    live_o_denoise.store(config.output_denoise);
    live_mode.store(config.mode);
    const bool started = job.start([this, config](tasks::JobContext context) mutable {
        {
            std::lock_guard lock(wait_mutex);
            worker_id = std::this_thread::get_id();
            worker_id_known = true;
        }
        run(std::move(config), context.stop);
        return std::monostate{};
    });
    if (!started) {
        const std::scoped_lock lock(mutex);
        snapshot = RealtimeHostStats{};
    }
    return started;
}

void RealtimeSession::Impl::stop() {
    std::lock_guard control(control_mutex);
    if (!job.running()) return;
    job.cancel();
    std::unique_lock wait_lock(wait_mutex);
    if (worker_id_known && worker_id == std::this_thread::get_id()) return;
    wait_cv.wait(wait_lock, [this] { return !job.running(); });
}

void RealtimeSession::Impl::update_live(const RealtimeLiveParams& params) {
    live_pitch.store(params.pitch);
    live_formant.store(params.formant);
    live_index_rate.store(params.index_rate);
    live_rms_mix.store(params.rms_mix);
    live_threshold.store(params.threshold);
    live_f0.store(params.f0_method);
    live_i_denoise.store(params.input_denoise);
    live_o_denoise.store(params.output_denoise);
    live_mode.store(params.mode);
}

RealtimeHostStats RealtimeSession::Impl::stats() const {
    const std::scoped_lock lock(mutex);
    return snapshot;
}

void RealtimeSession::Impl::run(RealtimeHostConfig config, std::stop_token token) {
    RealtimeHostStats stats;
    stats.loading = true;
    stats.status = "打开音频设备";
    stats.exclusive = config.wasapi_exclusive;
    stats.f0_name = std::string(realtime_f0_name(config.f0_method));
    stats.mode_name = std::string(realtime_mode_name(config.mode));
    publish(stats);

    try {
        // backend 先声明、transport 后声明：异常退出时先停流再释放模型。
		rvc_backend::RealtimeBackend backend;
		RealtimeTransport transport;
		const RealtimeTransportConfig transport_config = to_realtime_transport_config(config);

		// ---- 1) 设备（由传输适配器枚举/选择）----
		const auto selected = transport.select_devices(transport_config);
        if (!selected) throw std::runtime_error(selected.error());
        stats.input_device = selected->input_name;
        stats.output_device = selected->output_name;
        stats.status = "加载模型";
        publish(stats);

        // ---- 2) 模型 / 设备精度 / 索引（由推理后端完成）----
        const auto backend_config = to_realtime_backend_config(config);
        auto loaded = backend.load(backend_config);
        if (!loaded) throw std::runtime_error(loaded.error());
        stats.cuda = loaded->cuda;
        stats.fp16 = loaded->fp16;
        stats.device_label = std::string(loaded->cuda ? "CUDA" : "CPU") +
                             (loaded->fp16 ? " fp16" : " fp32") + " · " + loaded->precision_reason;
        stats.index_path = loaded->index_path;
        stats.status = "打开音频流";
        publish(stats);

        // ---- 3) 采样率 / 块大小 / 双工流（官方 start_vc：sr_model / sr_device）----
		auto opened = transport.open(transport_config, loaded->model_sample_rate);
        if (!opened) throw std::runtime_error(opened.error());
        const int sample_rate = opened->sample_rate;
        const int block_frames = opened->block_frames;

        // ---- 4) 实时引擎（构造/预热/降噪均在推理后端；服务只查块大小与编排）----
        stats.status = "构建实时引擎";
        publish(stats);
        auto engine_info = backend.create_engine(sample_rate, backend_config);
        if (!engine_info) throw std::runtime_error(engine_info.error());
        if (engine_info->block_frame != block_frames) {
            throw std::runtime_error("实时引擎块大小与音频流不一致（engine=" +
                                     std::to_string(engine_info->block_frame) +
                                     ", stream=" + std::to_string(block_frames) + "）");
        }
        stats.sample_rate = sample_rate;
        stats.block_frames = block_frames;
        stats.buffer_frames = opened->buffer_frames;
        stats.capture_bytes = opened->capture_bytes;
        stats.render_bytes = opened->render_bytes;
        stats.output_latency_ms = opened->output_latency_ms;
        stats.status = "预热门限 / CUDA Graph";
        publish(stats);
        stats.cuda_graphs = backend.prewarm_engine();
        backend.configure_denoise(sample_rate, block_frames, backend_config);

        // ---- 5) 启动音频线程，进入推理循环 ----
        if (auto started_stream = transport.start(); !started_stream) {
            throw std::runtime_error(started_stream.error());
        }
        stats.loading = false;
        stats.ready = true;
        stats.status = "运行中";
        publish(stats);

        const auto run_started = std::chrono::steady_clock::now();
        // R18：输入/输出缓冲一次预分配，每块只传指针给设备层（DuplexAudioStream 的环形缓冲
        // 直接 memcpy），推理循环内不再按值复制成员向量；设备回调的锁/分配已移到环形缓冲实现。
        std::vector<float> input(static_cast<std::size_t>(block_frames));
        std::vector<float> output(static_cast<std::size_t>(block_frames));
        RealtimeCapture capture(config.capture_wet, config.capture_dry, sample_rate);
        const bool capture_enabled = capture.enabled();
        std::uint64_t processed = 0;
        double total_block_ms = 0.0;
        double max_block_ms = 0.0;

        while (!token.stop_requested()) {
            if (!transport.read_block(input.data(), kQueueWaitMs)) {
                const RealtimeTransportStats device_stats = transport.stats();
                if (!device_stats.error.empty()) {
                    throw std::runtime_error("音频设备线程错误：" + device_stats.error);
                }
                if (!device_stats.running) {
                    throw std::runtime_error("音频流意外停止");
                }
                continue;
            }
            const bool input_denoise = live_i_denoise.load(std::memory_order_relaxed);
            const bool output_denoise = live_o_denoise.load(std::memory_order_relaxed);
            const int mode = live_mode.load(std::memory_order_relaxed);
            rvc_backend::RealtimeProcessParams params;
            params.pitch = static_cast<float>(live_pitch.load(std::memory_order_relaxed));
            params.formant = live_formant.load(std::memory_order_relaxed);
            params.index_rate = live_index_rate.load(std::memory_order_relaxed);
            params.rms_mix = live_rms_mix.load(std::memory_order_relaxed);
            params.threshold = live_threshold.load(std::memory_order_relaxed);
            params.f0_method = live_f0.load(std::memory_order_relaxed);
            params.input_denoise = input_denoise;
            params.output_denoise = output_denoise;
            params.mode = mode;

            const auto block_started = std::chrono::steady_clock::now();
            backend.process(input.data(), output.data(), static_cast<std::size_t>(block_frames), params);
            const double block_ms = std::chrono::duration<double, std::milli>(
                                        std::chrono::steady_clock::now() - block_started)
                                        .count();
            transport.write_block(output.data());
            ++processed;
            total_block_ms += block_ms;
            max_block_ms = std::max(max_block_ms, block_ms);
            if (capture_enabled) {
                capture.append_wet(output);
                capture.append_dry(input);
            }

            // 统计（官方 GUI 每块更新 infer_time / delay_time）。
            const RealtimeTransportStats device_stats = transport.stats();
            stats.captured_blocks = device_stats.captured_blocks;
            stats.rendered_blocks = device_stats.rendered_blocks;
            stats.capture_bytes = device_stats.capture_bytes;
            stats.render_bytes = device_stats.render_bytes;
            stats.dropped_blocks = device_stats.dropped_blocks;
            stats.underrun_blocks = device_stats.underrun_blocks;
            stats.processed_blocks = processed;
            stats.last_infer_ms = block_ms;
            stats.avg_infer_ms = total_block_ms / static_cast<double>(processed);
            stats.max_infer_ms = max_block_ms;
            stats.output_latency_ms = device_stats.output_latency_ms;
            const double denoise_extra =
                input_denoise ? std::min(config.crossfade_ms, 40.0) : 0.0;
            stats.algo_latency_ms = device_stats.output_latency_ms + config.block_ms +
                                    config.crossfade_ms + 10.0 + denoise_extra;
            stats.elapsed_seconds = std::chrono::duration<double>(
                                        std::chrono::steady_clock::now() - run_started)
                                        .count();
            stats.f0_name = std::string(realtime_f0_name(live_f0.load(std::memory_order_relaxed)));
            stats.mode_name = std::string(realtime_mode_name(mode));
            stats.exclusive = device_stats.exclusive;
            publish(stats);
        }

        const auto last = transport.stats();
        transport.stop();
        stats.ready = false;
        stats.loading = false;
        stats.status = std::format("已停止 · 输入/输出丢块 {}/{} · 回调最近/最长 {:.2f}/{:.2f} ms",
                                   last.input_dropped, last.output_dropped,
                                   last.callback_last_ns / 1e6, last.callback_max_ns / 1e6);
        publish(stats);

        // ---- 6) 自测采集写盘（官方 GUI 不落盘；仅配置了采集路径时启用）----
        if (capture_enabled) capture.flush();
    } catch (const std::exception& error) {
        stats.loading = false;
        stats.ready = false;
        stats.failed = true;
        stats.status = "失败";
        stats.error = error.what();
        publish(stats);
    } catch (...) {
        stats.loading = false;
        stats.ready = false;
        stats.failed = true;
        stats.status = "失败";
        stats.error = "未知异常";
        publish(stats);
    }
}

RealtimeSession::RealtimeSession() : impl_(std::make_unique<Impl>()) {}
RealtimeSession::~RealtimeSession() = default;
bool RealtimeSession::start(const RealtimeHostConfig& config) { return impl_->start(config); }
void RealtimeSession::stop() { impl_->stop(); }
bool RealtimeSession::busy() const { return impl_->job.running(); }
void RealtimeSession::update_live(const RealtimeLiveParams& params) { impl_->update_live(params); }
RealtimeHostStats RealtimeSession::stats() const { return impl_->stats(); }

} // namespace voc::audio
