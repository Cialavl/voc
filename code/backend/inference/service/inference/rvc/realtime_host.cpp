import std;
import voc.inference.service.runtime.gpu_abi;
import voc.inference.service.runtime;
import voc.inference.service.rvc;
import voc.inference.service.rvc.gpu_abi;
import voc.inference.service.rvc.realtime_transport;

import voc.foundation.paths;

namespace voc::audio {

// ============================================================================
// RealtimeHost 转发
// ============================================================================

namespace {

struct RealtimeGpuApi {
    gpu::RuntimeLibrary module;
    VocRvcGpuApiVersionFn version = nullptr;
    VocRvcRealtimeCreateFn create = nullptr;
    VocRvcRealtimeDestroyFn destroy = nullptr;
    VocRvcRealtimeStartFn start = nullptr;   // v2 入口（voc_rvc_realtime_start_v2，带 config_size）
    VocRvcRealtimeStopFn stop = nullptr;
    VocRvcRealtimeBusyFn busy = nullptr;
    VocRvcRealtimeUpdateFn update = nullptr;
    VocRvcRealtimeStatsFn stats = nullptr;
    bool available = false;
    std::string failure;   // 本次加载失败的诊断
};

const RealtimeGpuApi* realtime_gpu_api(std::string& error) {
    static std::mutex mutex;
    static std::optional<RealtimeGpuApi> ready;
    std::lock_guard lock(mutex);
    if (ready) return &*ready;
    auto loaded = []() -> RealtimeGpuApi {
        RealtimeGpuApi api;
        api.module = gpu::RuntimeLibrary::open_engine(VOC_INFERENCE_RVC_REALTIME);
        if (!api.module) {
            const std::string detail = voc::inference::describe(voc::gpu::last_load_diagnostic());
            api.failure = "无法加载实时 GPU 插件 voc_torch_gpu.dll：" +
                          (detail.empty() ? std::string("加载失败（未提供诊断）") : detail);
            return api;
        }
        api.version = api.module.symbol<VocRvcGpuApiVersionFn>("voc_rvc_gpu_api_version");
        api.create = api.module.symbol<VocRvcRealtimeCreateFn>("voc_rvc_realtime_create");
        api.destroy = api.module.symbol<VocRvcRealtimeDestroyFn>("voc_rvc_realtime_destroy");
        api.start = api.module.symbol<VocRvcRealtimeStartFn>("voc_rvc_realtime_start_v2");
        api.stop = api.module.symbol<VocRvcRealtimeStopFn>("voc_rvc_realtime_stop");
        api.busy = api.module.symbol<VocRvcRealtimeBusyFn>("voc_rvc_realtime_busy");
        api.update = api.module.symbol<VocRvcRealtimeUpdateFn>("voc_rvc_realtime_update");
        api.stats = api.module.symbol<VocRvcRealtimeStatsFn>("voc_rvc_realtime_stats");
        std::string missing;
        const auto require = [&missing](bool present, const char* name) {
            if (present) return;
            if (!missing.empty()) missing += ", ";
            missing += name;
        };
        require(api.version != nullptr, "voc_rvc_gpu_api_version");
        require(api.create != nullptr, "voc_rvc_realtime_create");
        require(api.destroy != nullptr, "voc_rvc_realtime_destroy");
        require(api.start != nullptr, "voc_rvc_realtime_start_v2");
        require(api.stop != nullptr, "voc_rvc_realtime_stop");
        require(api.busy != nullptr, "voc_rvc_realtime_busy");
        require(api.update != nullptr, "voc_rvc_realtime_update");
        require(api.stats != nullptr, "voc_rvc_realtime_stats");
        if (!missing.empty()) {
            api.failure = "实时 GPU 插件接口不兼容：voc_torch_gpu.dll 缺少导出 " + missing +
                          "（插件过旧或不是实时插件），必须与主程序同版本重建";
            return api;
        }
        // R01：先做 RVC 接口版本协商；插件与宿主版本不一致时在执行任何实时启动/打开设备之前失败。
        const std::uint32_t plugin_version = api.version(VOC_RVC_GPU_API_VERSION);
        if (plugin_version != VOC_RVC_GPU_API_VERSION) {
            api.failure = "实时 GPU 插件接口版本不兼容：模块报告版本 " + std::to_string(plugin_version) +
                          "，主程序要求版本 " + std::to_string(VOC_RVC_GPU_API_VERSION) +
                          "，必须与主程序同版本重建";
            return api;
        }
        api.available = true;
        return api;
    }();
    if (loaded.available) return &ready.emplace(std::move(loaded));
    if (loaded.module) loaded.failure += "。已加载的模块需退出程序后更换并重启";
    error = std::move(loaded.failure);
    return nullptr;
}

} // namespace

struct RealtimeHost::GpuBackend {
    const RealtimeGpuApi* api = nullptr;
    void* handle = nullptr;

    ~GpuBackend() {
        if (handle != nullptr && api != nullptr) {
            api->stop(handle);
            api->destroy(handle);
            handle = nullptr;
        }
    }

    bool open(std::string& error) {
        api = realtime_gpu_api(error);
        if (!api) return false;
        handle = api->create();
        if (handle == nullptr) {
            error = "实时 GPU 插件 voc_torch_gpu.dll 初始化失败：voc_rvc_realtime_create 返回空";
            return false;
        }
        return true;
    }

    bool start(const RealtimeHostConfig& config, std::string& error) {
        if (api == nullptr || handle == nullptr) {
            error = "实时 GPU 插件未初始化";
            return false;
        }
        VocRvcRealtimeConfigC request{};
        request.struct_size = static_cast<std::uint32_t>(sizeof(VocRvcRealtimeConfigC));
        request.api_version = VOC_RVC_GPU_API_VERSION;
        request.rvc_root = config.rvc_root.c_str();
        request.model_path = config.model_path.c_str();
        request.index_path = config.index_path.c_str();
        request.input_device = config.input_device.c_str();
        request.output_device = config.output_device.c_str();
        request.host_api = config.host_api.c_str();
        request.wasapi_exclusive = config.wasapi_exclusive ? 1 : 0;
        request.use_model_sample_rate = config.use_model_sample_rate ? 1 : 0;
        request.pitch = config.pitch;
        request.formant = config.formant;
        request.index_rate = config.index_rate;
        request.rms_mix = config.rms_mix;
        request.threshold = config.threshold;
        request.f0_method = config.f0_method;
        request.block_ms = config.block_ms;
        request.crossfade_ms = config.crossfade_ms;
        request.extra_ms = config.extra_ms;
        request.input_denoise = config.input_denoise ? 1 : 0;
        request.output_denoise = config.output_denoise ? 1 : 0;
        request.mode = config.mode;
        request.use_cuda = config.use_cuda ? 1 : 0;
        request.automatic_device = config.automatic_device ? 1 : 0;
        request.use_directml_features = config.use_directml_features ? 1 : 0;
        request.device_index = config.device_index;
        request.fp16_mode = config.fp16_mode.c_str();
        request.use_cuda_graphs = config.use_cuda_graphs ? 1 : 0;
        request.capture_wet = config.capture_wet.c_str();
        request.capture_dry = config.capture_dry.c_str();
        char start_error[512]{};
        if (api->start(handle, &request, static_cast<int>(sizeof(request)), start_error,
                       static_cast<int>(sizeof(start_error))) == 0) {
            error = start_error[0] != '\0'
                ? std::string(start_error)
                : std::string("实时 GPU 插件启动失败（未提供错误详情）");
            if (handle != nullptr) {
                api->destroy(handle);
                handle = nullptr;
            }
            return false;
        }
        return true;
    }

    void stop() {
        if (api != nullptr && handle != nullptr) api->stop(handle);
    }

    bool busy() const { return api != nullptr && handle != nullptr && api->busy(handle) != 0; }

    void update_live(const RealtimeLiveParams& params) {
        if (api == nullptr || handle == nullptr) return;
        VocRvcRealtimeLiveC live{};
        live.pitch = params.pitch;
        live.formant = params.formant;
        live.index_rate = params.index_rate;
        live.rms_mix = params.rms_mix;
        live.threshold = params.threshold;
        live.f0_method = params.f0_method;
        live.input_denoise = params.input_denoise ? 1 : 0;
        live.output_denoise = params.output_denoise ? 1 : 0;
        live.mode = params.mode;
        api->update(handle, &live);
    }

    RealtimeHostStats stats() const {
        RealtimeHostStats result;
        if (api == nullptr || handle == nullptr) return result;
        VocRvcRealtimeStatsC raw{};
        api->stats(handle, &raw);
        result.loading = raw.loading != 0;
        result.ready = raw.ready != 0;
        result.failed = raw.failed != 0;
        result.status = raw.status;
        result.error = raw.error;
        result.input_device = raw.input_device;
        result.output_device = raw.output_device;
        result.device_label = raw.device_label;
        result.f0_name = raw.f0_name;
        result.mode_name = raw.mode_name;
        result.index_path = raw.index_path;
        result.sample_rate = raw.sample_rate;
        result.block_frames = raw.block_frames;
        result.buffer_frames = raw.buffer_frames;
        result.capture_bytes = raw.capture_bytes;
        result.render_bytes = raw.render_bytes;
        result.exclusive = raw.exclusive != 0;
        result.cuda = raw.cuda != 0;
        result.fp16 = raw.fp16 != 0;
        result.cuda_graphs = raw.cuda_graphs != 0;
        result.captured_blocks = raw.captured_blocks;
        result.processed_blocks = raw.processed_blocks;
        result.rendered_blocks = raw.rendered_blocks;
        result.dropped_blocks = raw.dropped_blocks;
        result.underrun_blocks = raw.underrun_blocks;
        result.last_infer_ms = raw.last_infer_ms;
        result.avg_infer_ms = raw.avg_infer_ms;
        result.max_infer_ms = raw.max_infer_ms;
        result.output_latency_ms = raw.output_latency_ms;
        result.algo_latency_ms = raw.algo_latency_ms;
        result.elapsed_seconds = raw.elapsed_seconds;
        return result;
    }
};

RealtimeHost::RealtimeHost() : impl_(std::make_unique<RealtimeSession>()) {}
RealtimeHost::~RealtimeHost() = default;

bool RealtimeHost::start(const RealtimeHostConfig& config) {
    if (busy()) return false;
    stop();
    completed_gpu_stats_.reset();
    failed_stats_.reset();
    const RvcRealtimeDevicePolicy policy =
        resolve_realtime_device_policy(config.use_cuda, config.automatic_device, config.use_directml_features);
    if (rvc_realtime_policy_uses_gpu_plugin(policy)) {
        auto backend = std::make_unique<GpuBackend>();
        std::string plugin_error;
        const bool started = backend->open(plugin_error) && backend->start(config, plugin_error);
        if (started) {
            gpu_ = std::move(backend);
            return true;
        }
        if (rvc_realtime_policy_requires_cuda(policy)) {
            RealtimeHostStats failure;
            failure.failed = true;
            failure.status = "失败";
            failure.error = "显式 CUDA 请求失败：" +
                (plugin_error.empty() ? std::string("实时 GPU 插件不可用") : plugin_error);
            failed_stats_ = std::move(failure);
            return false;
        }
        // 只有 Auto 策略允许 GPU 插件缺失/启动失败后回退到内置实时宿主；
        // 内置宿主仍按同一策略尝试内置 CUDA，不可用再回退 CPU。
    }
    if (impl_->start(config)) return true;
    RealtimeHostStats failure;
    failure.failed = true;
    failure.status = "失败";
    failure.error = "实时宿主启动失败：内置实时会话未能启动（可能已有任务在运行）";
    failed_stats_ = std::move(failure);
    return false;
}

void RealtimeHost::stop() {
    if (gpu_) {
        gpu_->stop();
        completed_gpu_stats_ = gpu_->stats();
        gpu_.reset();
    }
    impl_->stop();
}

bool RealtimeHost::busy() const {
    if (gpu_) return gpu_->busy();
    return impl_->busy();
}

void RealtimeHost::update_live(const RealtimeLiveParams& params) {
    if (gpu_) {
        gpu_->update_live(params);
        return;
    }
    impl_->update_live(params);
}

RealtimeHostStats RealtimeHost::stats() const {
    if (gpu_) return gpu_->stats();
    if (completed_gpu_stats_) return *completed_gpu_stats_;
    if (failed_stats_) return *failed_stats_;
    return impl_->stats();
}

bool RealtimeHost::using_gpu_backend() const { return gpu_ != nullptr; }

// ============================================================================
// 设备枚举（页面 / 自测）
// ============================================================================

std::vector<std::string> realtime_host_api_names() {
    return transport_host_api_names();
}

RealtimeDeviceList enumerate_realtime_devices(std::string_view host_api) {
    return transport_enumerate_devices(host_api);
}
} // namespace voc::audio
