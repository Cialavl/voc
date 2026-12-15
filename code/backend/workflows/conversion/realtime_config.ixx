export module voc.workflows.conversion.realtime_config;
import std;
export import voc.inference.service.rvc;
export import voc.workflows.settings.config;

export namespace voc::workflows::conversion {

// 查询自动 CUDA 设备编号（对应既有 select_rvc_cuda_device()）；仅在 rvc_device == 2 时调用。
// 显式传入可让纯映射测试不接触 GPU/硬件探测。
using AutoCudaQuery = std::function<std::optional<int>()>;

// AppConfig -> RealtimeHostConfig 的纯映射（含秒 -> 毫秒换算、模型回退、设备策略）：
//   rvc_device 0 = CPU；1 = 显式 CUDA（use_cuda=true, automatic=false）；
//   2 = 自动设备（use_cuda=false, automatic=true，device_index 优先查询结果）；
//   3 = DirectML 特性（use_directml_features=true）。
// 不再在映射里写全局偏好；fp16_mode 直接透传 cfg.rvc_use_fp16。
audio::RealtimeHostConfig make_realtime_config(const AppConfig& cfg,
                                               const AutoCudaQuery& auto_cuda_device = {});

// 实时热更新参数（pitch/formant/index_rate/rms_mix/threshold/f0/降噪/模式）的纯映射。
audio::RealtimeLiveParams make_realtime_live_params(const AppConfig& cfg) noexcept;

} // namespace voc::workflows::conversion
