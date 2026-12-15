module;

#include <cstring>

module voc.inference.service.rvc.gpu_abi;
import std;
import voc.inference.service.rvc;
import voc.inference.service.rvc.rules;

extern "C++" {
namespace {

struct Handle {
    voc::audio::RealtimeSession host;
};

std::string text_of(const char* value) {
    return value == nullptr ? std::string() : std::string(value);
}

void copy_text(char* dst, int size, const std::string& text) {
    if (dst == nullptr || size <= 0) return;
    const std::size_t n = std::min<std::size_t>(static_cast<std::size_t>(size - 1), text.size());
    std::memcpy(dst, text.data(), n);
    dst[n] = '\0';
}

} // namespace

extern "C" __declspec(dllexport) void* voc_rvc_realtime_create() {
    return new Handle();
}

extern "C" __declspec(dllexport) void voc_rvc_realtime_destroy(void* raw) {
    delete static_cast<Handle*>(raw);
}

// R01 实时启动 v2：先校验空指针、config_size、api_version 与 struct_size，全部通过后才读取其他字段并启动宿主；
// 不匹配时在打开音频设备/加载模型之前返回“接口版本不兼容/必须与主程序同版本重建”。
extern "C" __declspec(dllexport) int voc_rvc_realtime_start_v2(void* raw, const VocRvcRealtimeConfigC* config,
                                                               int config_size, char* error, int error_size) {
    auto* handle = static_cast<Handle*>(raw);
    if (handle == nullptr || config == nullptr) {
        copy_text(error, error_size, "实时模块收到空参数");
        return 0;
    }
    if (config_size < static_cast<int>(sizeof(VocRvcRealtimeConfigC))) {
        copy_text(error, error_size,
                  "RVC 实时 GPU 插件接口布局不兼容：配置大小 " + std::to_string(config_size) +
                      " 小于本端要求 " + std::to_string(sizeof(VocRvcRealtimeConfigC)) +
                      "，必须与主程序同版本重建");
        return 0;
    }
    if (auto valid = voc::validate_rvc_gpu_abi_header(config->api_version, config->struct_size,
                                                      sizeof(VocRvcRealtimeConfigC), VOC_RVC_GPU_API_VERSION,
                                                      "RVC 实时 GPU 插件");
        !valid) {
        copy_text(error, error_size, valid.error());
        return 0;
    }
    voc::audio::RealtimeHostConfig request;
    request.rvc_root = text_of(config->rvc_root);
    request.model_path = text_of(config->model_path);
    request.index_path = text_of(config->index_path);
    request.input_device = text_of(config->input_device);
    request.output_device = text_of(config->output_device);
    request.host_api = config->host_api == nullptr ? "WASAPI" : std::string(config->host_api);
    request.wasapi_exclusive = config->wasapi_exclusive != 0;
    request.use_model_sample_rate = config->use_model_sample_rate != 0;
    request.pitch = config->pitch;
    request.formant = config->formant;
    request.index_rate = config->index_rate;
    request.rms_mix = config->rms_mix;
    request.threshold = config->threshold;
    request.f0_method = config->f0_method;
    request.block_ms = config->block_ms;
    request.crossfade_ms = config->crossfade_ms;
    request.extra_ms = config->extra_ms;
    request.input_denoise = config->input_denoise != 0;
    request.output_denoise = config->output_denoise != 0;
    request.mode = config->mode;
    request.use_cuda = config->use_cuda != 0;
    request.automatic_device = config->automatic_device != 0;
    request.use_directml_features = config->use_directml_features != 0;
    request.device_index = config->device_index;
    request.fp16_mode = text_of(config->fp16_mode);
    request.use_cuda_graphs = config->use_cuda_graphs != 0;
    request.capture_wet = text_of(config->capture_wet);
    request.capture_dry = text_of(config->capture_dry);
    if (!handle->host.start(request)) {
        const std::string detail = handle->host.stats().error;
        copy_text(error, error_size, detail.empty() ? "实时 GPU 宿主启动失败（已有任务）"
                                                     : "实时 GPU 宿主启动失败：" + detail);
        return 0;
    }
    return 1;
}

extern "C" __declspec(dllexport) void voc_rvc_realtime_stop(void* raw) {
    if (auto* handle = static_cast<Handle*>(raw)) handle->host.stop();
}

extern "C" __declspec(dllexport) int voc_rvc_realtime_busy(void* raw) {
    auto* handle = static_cast<Handle*>(raw);
    return handle != nullptr && handle->host.busy() ? 1 : 0;
}

extern "C" __declspec(dllexport) void voc_rvc_realtime_update(void* raw, const VocRvcRealtimeLiveC* live) {
    if (auto* handle = static_cast<Handle*>(raw); handle != nullptr && live != nullptr) {
        voc::audio::RealtimeLiveParams params;
        params.pitch = live->pitch;
        params.formant = live->formant;
        params.index_rate = live->index_rate;
        params.rms_mix = live->rms_mix;
        params.threshold = live->threshold;
        params.f0_method = live->f0_method;
        params.input_denoise = live->input_denoise != 0;
        params.output_denoise = live->output_denoise != 0;
        params.mode = live->mode;
        handle->host.update_live(params);
    }
}

extern "C" __declspec(dllexport) void voc_rvc_realtime_stats(void* raw, VocRvcRealtimeStatsC* out) {
    auto* handle = static_cast<Handle*>(raw);
    if (handle == nullptr || out == nullptr) return;
    const voc::audio::RealtimeHostStats stats = handle->host.stats();
    out->loading = stats.loading ? 1 : 0;
    out->ready = stats.ready ? 1 : 0;
    out->failed = stats.failed ? 1 : 0;
    copy_text(out->status, static_cast<int>(sizeof(out->status)), stats.status);
    copy_text(out->error, static_cast<int>(sizeof(out->error)), stats.error);
    copy_text(out->input_device, static_cast<int>(sizeof(out->input_device)), stats.input_device);
    copy_text(out->output_device, static_cast<int>(sizeof(out->output_device)), stats.output_device);
    copy_text(out->device_label, static_cast<int>(sizeof(out->device_label)), stats.device_label);
    copy_text(out->f0_name, static_cast<int>(sizeof(out->f0_name)), stats.f0_name);
    copy_text(out->mode_name, static_cast<int>(sizeof(out->mode_name)), stats.mode_name);
    copy_text(out->index_path, static_cast<int>(sizeof(out->index_path)), stats.index_path);
    out->sample_rate = stats.sample_rate;
    out->block_frames = stats.block_frames;
    out->buffer_frames = stats.buffer_frames;
    out->capture_bytes = stats.capture_bytes;
    out->render_bytes = stats.render_bytes;
    out->exclusive = stats.exclusive ? 1 : 0;
    out->cuda = stats.cuda ? 1 : 0;
    out->fp16 = stats.fp16 ? 1 : 0;
    out->cuda_graphs = stats.cuda_graphs ? 1 : 0;
    out->captured_blocks = stats.captured_blocks;
    out->processed_blocks = stats.processed_blocks;
    out->rendered_blocks = stats.rendered_blocks;
    out->dropped_blocks = stats.dropped_blocks;
    out->underrun_blocks = stats.underrun_blocks;
    out->last_infer_ms = stats.last_infer_ms;
    out->avg_infer_ms = stats.avg_infer_ms;
    out->max_infer_ms = stats.max_infer_ms;
    out->output_latency_ms = stats.output_latency_ms;
    out->algo_latency_ms = stats.algo_latency_ms;
    out->elapsed_seconds = stats.elapsed_seconds;
}
} // extern "C++"
