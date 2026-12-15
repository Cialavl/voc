module voc.workflows.conversion.realtime_config;
import std;

namespace voc::workflows::conversion {

audio::RealtimeHostConfig make_realtime_config(const AppConfig& cfg, const AutoCudaQuery& auto_cuda_device) {
    audio::RealtimeHostConfig config;
    config.rvc_root = cfg.rvc_root;
    config.model_path = cfg.rt_model.empty() ? cfg.rvc_model : cfg.rt_model;
    config.index_path = cfg.rt_index;
    config.host_api = cfg.rt_hostapi.empty() ? "WASAPI" : cfg.rt_hostapi;
    config.wasapi_exclusive = cfg.rt_wasapi_exclusive;
    config.input_device = cfg.rt_input_device;
    config.output_device = cfg.rt_output_device;
    config.use_model_sample_rate = cfg.rt_sr_mode == 0;
    config.pitch = cfg.rt_pitch;
    config.formant = cfg.rt_formant;
    config.index_rate = cfg.rt_index_rate;
    config.rms_mix = cfg.rt_rms_mix;
    config.threshold = cfg.rt_threshold;
    config.f0_method = cfg.rt_f0_method;
    // AppConfig 存秒（官方 realtime_gui 的 GUI 单位：block_time/crossfade_length/extra_time），
    // RealtimeHostConfig/RealtimeEngine 用毫秒。
    config.block_ms = cfg.rt_block_time * 1000.0;
    config.crossfade_ms = cfg.rt_crossfade * 1000.0;
    config.extra_ms = cfg.rt_extra_time * 1000.0;
    config.input_denoise = cfg.rt_i_noise_reduce;
    config.output_denoise = cfg.rt_o_noise_reduce;
    config.mode = cfg.rt_mode;
    const std::optional<int> auto_cuda =
        cfg.rvc_device == 2 && auto_cuda_device ? auto_cuda_device() : std::nullopt;
    config.use_cuda = cfg.rvc_device == 1;
    config.automatic_device = cfg.rvc_device == 2;
    config.use_directml_features = cfg.rvc_device == 3;
    config.device_index = auto_cuda.value_or(cfg.rvc_device_index);
    config.fp16_mode = cfg.rvc_use_fp16;
    config.use_cuda_graphs = true; // 官方实时路径默认启用 CUDA Graph
    return config;
}

audio::RealtimeLiveParams make_realtime_live_params(const AppConfig& cfg) noexcept {
    audio::RealtimeLiveParams live;
    live.pitch = cfg.rt_pitch;
    live.formant = cfg.rt_formant;
    live.index_rate = cfg.rt_index_rate;
    live.rms_mix = cfg.rt_rms_mix;
    live.threshold = cfg.rt_threshold;
    live.f0_method = cfg.rt_f0_method;
    live.input_denoise = cfg.rt_i_noise_reduce;
    live.output_denoise = cfg.rt_o_noise_reduce;
    live.mode = cfg.rt_mode;
    return live;
}

} // namespace voc::workflows::conversion
