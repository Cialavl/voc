#pragma once
// 实时变声主机：设备链路 + RVC 实时引擎 + TorchGate 降噪 + 统计/自测。
//
// 对齐官方 realtime_gui.py：
//   GUIConfig（46-65）        → RealtimeHostConfig 的默认值；
//   start_vc()/start_stream() → RealtimeHost::start()（加载模型 → 打开 WASAPI 双工流 → 预热门限）；
//   audio_callback()          → worker 线程（read_block → 降噪 → engine.process → 降噪 → write_block）；
//   I_noise_reduce/O_noise_reduce（806-850）→ input_denoise/output_denoise（TorchGate）；
//   function = im / vc（519-520）→ mode（0 = 输出变声 / 1 = 输入监听）；
//   delay_time / infer_time（407-410,474-485）→ algo_latency_ms / last_infer_ms。
//
// 线程模型：start() 起一条 worker 线程（加载模型 + 运行推理循环 + 收集统计），
// stop() 请求停止并 join；音频层的采集/播放线程在 DuplexAudioStream 内部。
// 实时参数（pitch/formant/index_rate/rms_mix/threshold/f0/降噪开关/模式）可热更新
// （update_live），块长/交叉淡化/额外推理时长需重启（与官方「其它参数不支持热更新」一致）。
#include "core/config.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace voc::audio {

/// 已实现的 Windows hostapi 下拉。
std::vector<std::string> realtime_host_api_names();

struct RealtimeDeviceEntry {
    std::string id;                 // WASAPI endpoint id
    std::string name;               // 友好名（UTF-8）
    bool is_default = false;
    int default_sample_rate = 0;
    int channels = 0;
};

struct RealtimeDeviceList {
    std::vector<RealtimeDeviceEntry> inputs;
    std::vector<RealtimeDeviceEntry> outputs;
    std::string default_input_name;
    std::string default_output_name;
    std::string error;
};

/// 枚举实时页的设备列表（WASAPI；失败/无设备时 error 给出可读原因）。
RealtimeDeviceList enumerate_realtime_devices(std::string_view host_api = "WASAPI");

/// 实时页启动参数（从 AppConfig + 页面状态构建，见 page_realtime / run_realtime_selftest）。
struct RealtimeHostConfig {
    std::string rvc_root;
    std::string model_path;
    std::string index_path;          // 空 = 按官方规则自动匹配 added 索引
    std::string input_device;        // 设备名或 endpoint id（空 = 默认录音设备）
    std::string output_device;       // 设备名或 endpoint id（空 = 默认播放设备）
    std::string host_api = "WASAPI";
    bool wasapi_exclusive = false;
    bool use_model_sample_rate = true;   // true = sr_model；false = sr_device
    int pitch = 0;
    float formant = 0.0F;
    float index_rate = 0.0F;
    float rms_mix = 0.0F;
    float threshold = -60.0F;
    int f0_method = 0;               // 0 = rmvpe / 1 = pm / 2 = fcpe（与 AppConfig.rvc_f0_method 同语义）
    double block_ms = 250.0;
    double crossfade_ms = 50.0;
    double extra_ms = 2500.0;
    bool input_denoise = false;
    bool output_denoise = false;
    int mode = 0;                    // 0 = 输出变声（vc）/ 1 = 输入监听（im）
    bool use_cuda = false;
    bool use_directml_features = false;
    int device_index = 0;            // CUDA 或 DirectML 编号
    std::string fp16_mode = "auto";  // auto/on/off（官方 get_device_dtype_sm 规则）
    bool use_cuda_graphs = true;     // 实时 net_g / HuBERT CUDA Graph（官方 realtime 默认开）
    std::string capture_wet;         // 非空 = 把播放的湿声累计写成 WAV（自测）
    std::string capture_dry;         // 非空 = 把采集的原始声累计写成 WAV（自测 A/B）
};

/// 可热更新的实时参数（官方事件循环里的 hot update 参数）。
struct RealtimeLiveParams {
    int pitch = 0;
    float formant = 0.0F;
    float index_rate = 0.0F;
    float rms_mix = 0.0F;
    float threshold = -60.0F;
    int f0_method = 0;
    bool input_denoise = false;
    bool output_denoise = false;
    int mode = 0;
};

struct RealtimeHostStats {
    bool loading = false;        // 加载模型 / 打开设备中
    bool ready = false;          // 双工流运行中
    bool failed = false;
    std::string status;          // 当前阶段文案
    std::string error;           // 失败原因（可读中文）
    std::string input_device;
    std::string output_device;
    std::string device_label;    // 例："CUDA:0 fp16 (auto) + CUDA Graph"
    std::string f0_name;         // "rmvpe" / "pm" / "fcpe"
    std::string mode_name;       // "输出变声" / "输入监听"
    std::string index_path;      // 实际加载的索引（空 = 无）
    int sample_rate = 0;
    int block_frames = 0;
    int buffer_frames = 0;
    int capture_bytes = 4;   // 4 = float32 / 2 = 独占 PCM16 回退
    int render_bytes = 4;
    bool exclusive = false;
    bool cuda = false;
    bool fp16 = false;
    bool cuda_graphs = false;
    std::uint64_t captured_blocks = 0;
    std::uint64_t processed_blocks = 0;
    std::uint64_t rendered_blocks = 0;
    std::uint64_t dropped_blocks = 0;
    std::uint64_t underrun_blocks = 0;
    double last_infer_ms = 0.0;
    double avg_infer_ms = 0.0;
    double max_infer_ms = 0.0;
    double output_latency_ms = 0.0;
    double algo_latency_ms = 0.0;
    double elapsed_seconds = 0.0;
};

class RealtimeHost {
 public:
    RealtimeHost();
    ~RealtimeHost();
    RealtimeHost(const RealtimeHost&) = delete;
    RealtimeHost& operator=(const RealtimeHost&) = delete;

    /// 异步启动（加载模型 / 打开设备 / 进入推理循环）；失败原因稍后经 stats().error 读取。
    /// 已启动时返回 false。
    bool start(const RealtimeHostConfig& config);
    /// 请求停止并 join（幂等；可重复调用）。
    void stop();
    bool busy() const;
    void update_live(const RealtimeLiveParams& params);
    RealtimeHostStats stats() const;
    /// 当前是否由 rvc_realtime_gpu.dll 提供实时宿主（false = 主程序 CPU 宿主）。
    bool using_gpu_backend() const;

 private:
    struct Impl;
    struct GpuBackend;
    std::unique_ptr<Impl> impl_;
    std::unique_ptr<GpuBackend> gpu_;
};

// ============================================================================
// headless 自测（VOC_REALTIME_SELFTEST=1）
// ============================================================================

/// 自测项：
///   1) WASAPI 设备枚举（打印输入/输出设备 + 默认设备）；
///   2) TorchGate 数值自检（合成信号 SNR 提升 + 导出 float32 原始数据供官方 Python 对拍）；
///   3) 实时引擎合成自检（加载模型 → 预热门限 → 合成若干块 → 写湿声 WAV，打印块耗时/RTF）；
///   4) 默认设备双工实跑 N 秒（无设备/无权限 → 打印可读原因并跳过；不崩溃）。
/// 返回进程退出码：0 = 通过或按约定跳过；1 = 出现真实错误（模型加载失败/推理异常等）。
int run_realtime_selftest(const AppConfig& config);

}  // namespace voc::audio
