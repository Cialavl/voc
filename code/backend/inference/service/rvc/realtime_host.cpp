#include <windows.h>
#include <cstdlib>
import std;
import voc.inference.service.detail.gpu_abi.inference_gpu;
import voc.inference.service.detail.runtime_library;
import voc.inference.service.rvc;
import voc.inference.service.rvc.gpu_abi;
import voc.audio.devices;

import voc.foundation.paths;

namespace voc::audio {

// ============================================================================
// RealtimeHost 转发
// ============================================================================

namespace {

struct RealtimeGpuApi {
    HMODULE module = nullptr;
    VocRvcRealtimeCreateFn create = nullptr;
    VocRvcRealtimeDestroyFn destroy = nullptr;
    VocRvcRealtimeStartFn start = nullptr;
    VocRvcRealtimeStopFn stop = nullptr;
    VocRvcRealtimeBusyFn busy = nullptr;
    VocRvcRealtimeUpdateFn update = nullptr;
    VocRvcRealtimeStatsFn stats = nullptr;
};

const RealtimeGpuApi* realtime_gpu_api() {
    static const RealtimeGpuApi api = []() -> RealtimeGpuApi {
        RealtimeGpuApi result;
        std::vector<std::string> candidates;
        if (const char* env = std::getenv("VOC_RVC_REALTIME_GPU_DLL"); env != nullptr && *env != '\0')
            candidates.emplace_back(env);
        const auto engine = path_join(exe_directory(), "voc_torch_gpu.dll");
        candidates.push_back(engine);
        candidates.push_back(path_join(exe_directory(), "rvc_realtime_gpu.dll"));
        for (const std::string& candidate : candidates) {
            const auto module = candidate == engine
                ? static_cast<HMODULE>(gpu::open_engine_backend(VOC_INFERENCE_RVC_REALTIME))
                : LoadLibraryW(to_path(candidate).c_str());
            if (module == nullptr) continue;
            RealtimeGpuApi loaded;
            loaded.module = module;
            loaded.create = reinterpret_cast<VocRvcRealtimeCreateFn>(GetProcAddress(module, "voc_rvc_realtime_create"));
            loaded.destroy = reinterpret_cast<VocRvcRealtimeDestroyFn>(GetProcAddress(module, "voc_rvc_realtime_destroy"));
            loaded.start = reinterpret_cast<VocRvcRealtimeStartFn>(GetProcAddress(module, "voc_rvc_realtime_start"));
            loaded.stop = reinterpret_cast<VocRvcRealtimeStopFn>(GetProcAddress(module, "voc_rvc_realtime_stop"));
            loaded.busy = reinterpret_cast<VocRvcRealtimeBusyFn>(GetProcAddress(module, "voc_rvc_realtime_busy"));
            loaded.update = reinterpret_cast<VocRvcRealtimeUpdateFn>(GetProcAddress(module, "voc_rvc_realtime_update"));
            loaded.stats = reinterpret_cast<VocRvcRealtimeStatsFn>(GetProcAddress(module, "voc_rvc_realtime_stats"));
            if (loaded.create && loaded.destroy && loaded.start && loaded.stop && loaded.busy && loaded.update && loaded.stats)
                return loaded;
            FreeLibrary(module);
        }
        return result;
    }();
    return api.module == nullptr ? nullptr : &api;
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

    bool open() {
        api = realtime_gpu_api();
        if (api == nullptr) return false;
        handle = api->create();
        return handle != nullptr;
    }

    bool start(const RealtimeHostConfig& config) {
        if (api == nullptr || handle == nullptr) return false;
        VocRvcRealtimeConfigC request{};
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
        request.use_directml_features = config.use_directml_features ? 1 : 0;
        request.device_index = config.device_index;
        request.fp16_mode = config.fp16_mode.c_str();
        request.use_cuda_graphs = config.use_cuda_graphs ? 1 : 0;
        request.capture_wet = config.capture_wet.c_str();
        request.capture_dry = config.capture_dry.c_str();
        char error[512]{};
        if (api->start(handle, &request, error, static_cast<int>(sizeof(error))) == 0) {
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
    if (config.use_cuda) {
        auto backend = std::make_unique<GpuBackend>();
        if (backend->open() && backend->start(config)) {
            gpu_ = std::move(backend);
            return true;
        }
    }
    return impl_->start(config);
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
    return impl_->stats();
}

bool RealtimeHost::using_gpu_backend() const { return gpu_ != nullptr; }

// ============================================================================
// 设备枚举（页面 / 自测）
// ============================================================================

std::vector<std::string> realtime_host_api_names() {
    std::vector<std::string> names;
    for (const HostApiInfo& api : host_apis()) names.push_back(api.name);
    if (names.empty()) names.push_back("WASAPI");
    return names;
}

RealtimeDeviceList enumerate_realtime_devices(std::string_view host_api) {
    RealtimeDeviceList result;
    const AudioDeviceList devices = enumerate_audio_devices(host_api);
    const auto convert = [](const std::vector<AudioDevice>& source) {
        std::vector<RealtimeDeviceEntry> target;
        target.reserve(source.size());
        for (const AudioDevice& device : source) {
            RealtimeDeviceEntry entry;
            entry.id = device.id;
            entry.name = device.name;
            entry.is_default = device.is_default;
            entry.default_sample_rate = device.default_sample_rate;
            entry.channels = device.max_channels;
            target.push_back(std::move(entry));
        }
        return target;
    };
    result.inputs = convert(devices.inputs);
    result.outputs = convert(devices.outputs);
    for (const AudioDevice& device : devices.inputs) {
        if (device.is_default) result.default_input_name = device.name;
    }
    for (const AudioDevice& device : devices.outputs) {
        if (device.is_default) result.default_output_name = device.name;
    }
    result.error = devices.error;
    return result;
}
} // namespace voc::audio
