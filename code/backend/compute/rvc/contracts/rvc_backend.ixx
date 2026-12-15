export module voc.rvc.backend;
import std;
export import rvc.io.format;
export import rvc.runtime;

// RVC 推理后端端口（项目自有接口）。
//
// 服务层只依赖本模块的项目类型与不透明后端对象；Torch/CUDA、模型、张量、
// 精度探测、模型缓存与实时引擎全部由 Torch 推理后端实现。本模块不包含或导出
// 任何第三方张量/设备库类型。

export extern "C++" {

namespace voc::rvc_backend {

/// 宿主内存中的单声道 float32 音频。
struct HostAudio {
    int sample_rate = 0;
    std::vector<float> samples;
};

struct NormalizedAudio {
    HostAudio audio;
    double peak_before = 0.0;
};

// ---------------------------------------------------------------------------
// 离线转换后端
// ---------------------------------------------------------------------------

struct OfflineBackendRequest {
    // load() 只读取资源/设备相关字段（rvc_root/model_path/device/automatic_device 等）；
    // convert() 按“本次请求”完整使用下列全部字段（每个文件单独生效，不固化到后端状态）。
    std::string rvc_root;
    std::string model_path;
    std::string index_path;
    std::string f0_method = "rmvpe";
    int pitch = 0;
    float index_rate = 0.75F;
    float protect = 0.33F;
    float rms_mix = 1.0F;
    int resample_sr = 0;
    std::int64_t sid = 0;
    int output_format = 0;
    int bitrate_kbps = 192;
    bool use_cuda = false;
    bool automatic_device = false;
    bool use_directml = false;
    int device_index = 0;
    bool use_fp16 = false;
    std::string fp16_mode = "auto";
    int x_pad = -1;
    int x_query = -1;
    int x_center = -1;
    int x_max = -1;
    std::int64_t seed = -1;
};

struct OfflineDevicePlan {
    bool use_cuda = false;
    bool use_directml = false;
    bool use_fp16 = false;
    int device_index = 0;
    rvc::Device device = rvc::Device::cpu();
    rvc::DataType dtype = rvc::DataType::Float32;
    std::string precision_mode_name;
    std::string precision_reason;
};

struct OfflineSpeaker {
    std::int64_t id = 0;
    std::string name;
};

struct OfflineModelInfo {
    int target_sample_rate = 0;
    int speaker_count = 0;
    bool model_has_f0 = true;
    bool dml_active = false;
    bool cuda = false;
    bool fp16 = false;
    bool index_loaded = false;
    std::vector<OfflineSpeaker> speakers;
    // 设备档默认切段参数（load 时 apply_device_chunk_profile 的结果；不含任何请求级 x_* 覆盖）。
    int x_pad = 1;
    int x_query = 6;
    int x_center = 38;
    int x_max = 41;
};

struct OfflineResult {
    std::vector<float> samples;
    int sample_rate = 0;
    float audio_seconds = 0.0F;
};

/// 决定本次离线转换的实际设备/精度，并把实际选择写回 request（use_cuda/device_index）。
/// 显式 CUDA 不可用返回错误；自动模式允许回退并向 log 写入告警。
std::expected<OfflineDevicePlan, std::string> resolve_offline_device(
    OfflineBackendRequest& request, const std::function<void(const std::string&, int)>& log);

/// Torch 侧离线模型缓存与执行对象。服务只持有本类型指针与项目元数据。
class OfflineBackend {
 public:
    OfflineBackend();
    ~OfflineBackend();
    OfflineBackend(const OfflineBackend&) = delete;
    OfflineBackend& operator=(const OfflineBackend&) = delete;

    /// 释放旧模型后按 plan 加载并迁移 HuBERT/net_g 与索引，并记录设备档默认切段参数。
    /// R02：这里只建立模型/索引/设备/精度资源，绝不把 pitch/index_rate/protect/rms_mix/
    /// resample_sr/sid/f0_method/x_*/seed 固化为持久管线选项；音高模型仅在缺少必需资源时
    /// 于加载前按本次请求的有效 f0 方法与 if_f0 预检（R21），RMVPE/FCPE 的惰性加载在 convert 内。
    std::expected<OfflineModelInfo, std::string> load(
        const OfflineBackendRequest& request, const OfflineDevicePlan& plan,
        const std::string& resolved_index_path,
        const std::function<void(const std::string&, int)>& log,
        const std::function<void(float, const std::string&)>& progress);

    /// 读取输入音频为宿主单声道 float32；resample/normalize 保持原 Torch 数值口径。
    std::expected<HostAudio, std::string> load_audio(const std::string& input_path) const;
    std::expected<HostAudio, std::string> resample_input(const HostAudio& audio) const;
    NormalizedAudio normalize_input_peak(const HostAudio& audio, double ceiling = 0.95) const;

    /// 执行一次离线推理：每次都用本次 request 重建管线选项（x_* 用 request>=1 覆盖设备档默认；
    /// 无 f0 模型有效 f0="none"），每个文件前按 seed 重置 RNG；RMVPE/FCPE 按本次有效 f0 惰性加载；
    /// OfflineResult.sample_rate 始终等于实际重采样后的输出采样率。
    std::expected<OfflineResult, std::string> convert(
        const HostAudio& audio, const OfflineBackendRequest& request,
        const std::function<void(const std::string&, int)>& log);

 private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/// 把宿主 float32 样本按既有 RVC 编码路径写出（WAV 16/24/32f、FLAC、MP3、M4A）。
std::expected<void, std::string> write_host_audio_file(
    const std::string& output_path, std::span<const float> samples, int sample_rate,
    rvc::io::AudioFormat format, int wav_bits = 16, int bitrate_kbps = 192);

// ---------------------------------------------------------------------------
// 实时变声后端
// ---------------------------------------------------------------------------

struct RealtimeBackendConfig {
    std::string rvc_root;
    std::string model_path;
    std::string index_path;
    bool use_cuda = false;
    bool automatic_device = false;
    bool use_directml_features = false;
    int device_index = 0;
    std::string fp16_mode = "auto";
    double block_ms = 250.0;
    double crossfade_ms = 50.0;
    double extra_ms = 2500.0;
    bool input_denoise = false;
    bool output_denoise = false;
    bool use_cuda_graphs = true;
    // 引擎自检使用的初始实时参数（常规运行由 process 的逐块参数决定）。
    int pitch = 0;
    float formant = 0.0F;
    float index_rate = 0.0F;
    float rms_mix = 0.0F;
    float threshold = -60.0F;
    int f0_method = 0;
};

struct RealtimeModelInfo {
    bool cuda = false;
    bool fp16 = false;
    std::string precision_reason;
    std::string index_path;
    int model_sample_rate = 48000;
};

struct RealtimeEngineInfo {
    int block_frame = 0;
    int crossfade_frame = 0;
    int sola_buffer_frame = 0;
    int sola_search_frame = 0;
    int extra_frame = 0;
};

struct RealtimeProcessParams {
    float pitch = 0.0F;
    float formant = 0.0F;
    float index_rate = 0.0F;
    float rms_mix = 0.0F;
    float threshold = 0.0F;
    int f0_method = 0;          // AppConfig 口径：0=rmvpe / 1=pm / 2=fcpe
    bool input_denoise = false;
    bool output_denoise = false;
    int mode = 0;               // 0=输出变声 / 1=输入监听
};

/// Torch 侧实时模型/引擎/降噪状态。服务只负责音频流、线程、统计和实时参数镜像。
class RealtimeBackend {
 public:
    RealtimeBackend();
    ~RealtimeBackend();
    RealtimeBackend(const RealtimeBackend&) = delete;
    RealtimeBackend& operator=(const RealtimeBackend&) = delete;

    std::expected<RealtimeModelInfo, std::string> load(const RealtimeBackendConfig& config);
    std::expected<RealtimeEngineInfo, std::string> create_engine(
        int sample_rate, const RealtimeBackendConfig& config);
    bool prewarm_engine();
    void configure_denoise(int sample_rate, int block_frames, const RealtimeBackendConfig& config);
    void process(const float* input, float* output, std::size_t frames,
                 const RealtimeProcessParams& params);

 private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// ---------------------------------------------------------------------------
// headless 自检（仅 CPU 主程序的实时会话调用；诊断与数值逻辑在 Torch 后端）
// ---------------------------------------------------------------------------

using BackendLogLine = std::function<void(std::string_view)>;

bool run_torchgate_selfcheck(const BackendLogLine& write_line, const std::string& prefix);
bool run_realtime_engine_selfcheck(const RealtimeBackendConfig& config,
                                   const BackendLogLine& write_line, const std::string& prefix);

}  // namespace voc::rvc_backend

}
