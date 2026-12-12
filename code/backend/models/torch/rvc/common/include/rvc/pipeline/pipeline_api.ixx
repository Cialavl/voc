module;
#include <c10/core/Device.h>
#include <torch/types.h>

export module rvc.pipeline;
import std;
export import rvc.core.api;
export import rvc.index.api;
export import rvc.io;
export import rvc.models;
export import rvc.models.fcpe;
export import rvc.models.hubert;
export import rvc.models.rmvpe;
export import rvc.models.synthesizer;

export extern "C++" {

namespace rvc::models::dml {
class DmlBackend;
}  // namespace rvc::models::dml

namespace rvc::pipeline {

/// 离线转换参数（对应 WebUI 的 vc_single 参数 + 显存档位决定的切段参数）。
struct OfflineOptions {
    std::int64_t f0_up_key = 0;
    /// 索引检索占比，官方 WebUI 单次推理 / infer/cli.py 默认 0.75（webui.py:1916-1922、cli.py:65）。
    /// 0 = 不使用索引（官方传 --index-rate 0）；索引由调用方加载后挂在 index 成员上。
    float index_rate = 0.75F;
    float protect = 0.33F;
    float rms_mix_rate = 1.0F;
    int resample_sr = 0;
    std::string f0_method = "rmvpe";
    std::int64_t sid = 0;

    // 切段参数：WebUI 按显存选档；CPU(fp32) 默认 1/6/38/41，fp16 默认 3/10/60/65。
    std::int64_t x_pad = 1;
    std::int64_t x_query = 6;
    std::int64_t x_center = 38;
    std::int64_t x_max = 41;

    // 测试用：按顺序注入 net_g 的 z 噪声 / 谐波源噪声（Python 参考里捕获的 randn_like）。
    std::vector<torch::Tensor> z_noises;
    std::vector<torch::Tensor> source_noises;

    /// 可选 faiss 索引（index_rate != 0 时必须提供）；对应 WebUI 的 added_*.index。
    std::shared_ptr<const index::FaissIndex> index;

    /// 推理设备；模型需先调用 to(device, dtype) 迁移（OfflinePipeline 不修改传入的模型）。
    torch::Device device = torch::kCPU;

    /// 推理精度：torch::kFloat32（默认）或 torch::kFloat16。
    /// fp16 只支持 CUDA（CPU 上 half 的卷积/矩阵乘内核不可用，模型类会直接拒绝）；
    /// 调用方须先把三个模型都 to(device, dtype)，否则构造函数会报 device/dtype 不一致。
    torch::ScalarType dtype = torch::kFloat32;

    /// 计算后端：Torch = 现有 CPU/CUDA 路径（默认，逐字节不变）；
    /// Dml = 三个网络前向走 ONNX Runtime DirectML（其余 DSP/索引/后处理仍是 torch CPU，
    /// 且 device 必须是 CPU、dtype 必须是 float32）。Dml 时 dml 成员必须非空。
    enum class Backend { Torch, Dml };
    Backend backend = Backend::Torch;

    /// DML 第三后端会话集（非空 = 启用 DML；由 models::dml::DmlBackend::load 构建）。
    std::shared_ptr<models::dml::DmlBackend> dml;

    /// DML 资产目录 / onnxruntime.dll（仅记录用途：实际加载已完成在 DmlBackend 内；
    /// 保留在 OfflineOptions 便于调用方/日志展示，CPU/CUDA 路径忽略）。
    std::filesystem::path onnx_dir;
    std::filesystem::path ort_dll;
};

/// fp16 显存分档（对齐官方 configs/config.py::device_config）：
/// dtype == kHalf 且切段参数仍是 fp32 默认值（1/6/38/41）时改为 3/10/60/65；
/// 其它情况（显式设置过、或 dtype == kFloat32）一律不改，尊重调用方的显式配置。
inline void apply_half_precision_profile(OfflineOptions& options) {
    if (options.dtype != torch::kHalf) {
        return;
    }
    if (options.x_pad == 1 && options.x_query == 6 && options.x_center == 38 &&
        options.x_max == 41) {
        options.x_pad = 3;
        options.x_query = 10;
        options.x_center = 60;
        options.x_max = 65;
    }
}

struct OfflineChunkProfile {
    std::int64_t pad;
    std::int64_t query;
    std::int64_t center;
    std::int64_t max;
};

/// 源项目的精度/总显存分档。内存参数表示选中 CUDA 设备的总显存，单位为字节。
OfflineChunkProfile select_offline_chunk_profile(torch::ScalarType dtype,
                                                  std::optional<std::uint64_t> cuda_memory_bytes);

/// 为尚未应用显式切段参数的选项写入设备分档。
void apply_device_chunk_profile(OfflineOptions& options);

/// RVC 离线变声（infer/vc/pipeline.py 的 C++ 版）。
class OfflinePipeline {
 public:
    /// fcpe：可选；f0_method=="fcpe" 时必须提供（与 rmvpe 一样由调用方加载/持有）。
    OfflinePipeline(const models::HubertModel& hubert,
                    const models::Synthesizer& synthesizer,
                    const models::Rmvpe& rmvpe,
                    OfflineOptions options,
                    const models::Fcpe* fcpe = nullptr);

    /// RMVPE can be omitted for a non-F0 model or a different pitch extractor.
    OfflinePipeline(const models::HubertModel& hubert,
                    const models::Synthesizer& synthesizer,
                    const models::Rmvpe* rmvpe,
                    OfflineOptions options,
                    const models::Fcpe* fcpe = nullptr);

    /// DML 第三后端：HuBERT/RMVPE 网络/net_g 前向走 ONNX Runtime DML EP，其余阶段仍用现有
    /// torch CPU 实现。config 来自 .pth（调用方已用 io::load_checkpoint 解出），rmvpe 仍需
    /// 传入（mel 前端与 decode 留在 C++ Rmvpe），fcpe 可选（f0_method=="fcpe" 时仍是 TorchScript CPU）。
    ///
    /// options.backend 必须为 Backend::Dml、options.dml 非空、device==CPU、dtype==float32。
    OfflinePipeline(std::shared_ptr<models::dml::DmlBackend> dml,
                    models::SynthesizerConfig config,
                    OfflineOptions options,
                    const models::Rmvpe* rmvpe,
                    const models::Fcpe* fcpe = nullptr);

    /// audio: [N] float32 @16 kHz → 目标采样率 float32 波形。
    std::expected<torch::Tensor, std::string> process(const torch::Tensor& audio_16k) const;

    int target_sample_rate() const;

 private:
    torch::Tensor vc(const torch::Tensor& audio0,
                     const std::optional<torch::Tensor>& pitch,
                     const std::optional<torch::Tensor>& pitchf,
                     std::size_t chunk_index) const;
    torch::Tensor change_rms(const torch::Tensor& input_16k,
                             const torch::Tensor& output,
                             int target_sample_rate) const;

    const models::HubertModel* hubert_ = nullptr;
    const models::Synthesizer* synthesizer_ = nullptr;
    const models::Rmvpe* rmvpe_ = nullptr;
    const models::Fcpe* fcpe_ = nullptr;
    std::shared_ptr<models::dml::DmlBackend> dml_;
    models::SynthesizerConfig config_;
    OfflineOptions options_;
    mutable std::unique_ptr<core::CudaGraphCache> graph_cache_;
    bool if_f0_ = true;
    std::int64_t nsf_upsample_ = 0;  ///< prod(config.upsample_rates)；DML 生成 src_noise 用
    mutable torch::Tensor index_vectors_;  // reconstruct_n 结果缓存（[ntotal, d]）
};

}  // namespace rvc::pipeline

// 实时推理引擎（VST worker 用）。
//
// 对应 Python 的两层实现：
//   RVCRealtimeVST/worker/rvc_worker.py::RVCStreamEngine.process
//      —— 宿主采样率缓冲、gate、输入/输出 sinc 重采样、SOLA、rms mix；
//   infer/rtrvc.py::RVC.infer
//      —— HuBERT 特征、可选索引检索、f0 + pitch 缓存、net_g 实时推理、formant 重采样。
//
// 线程模型：单线程、非线程安全（与 VST worker 的推理线程一致）。
// 设备/dtype：模型需由调用方先 to(config.device[, dtype])（fp16 仅 CUDA；引擎按
//   synthesizer_.dtype()/hubert_.dtype() 适配模型输入与噪声，内部缓冲/窗口/重采样/
//   RMS/SOLA 保持 float32）；输入输出是宿主内存 float32，输出前统一拷回 CPU。
// CUDA Graph：config.use_cuda_graphs = true 且模型在 CUDA 时，用 rvc::core::CudaGraphCache
//   缓存 “HuBERT extract” 与 “net_g 实时推理” 两段固定形状调用（噪声作为 graph 输入，
//   保证每块随机性）；capture 失败会自动回退 eager（stderr 警告一次，不崩溃）。

namespace rvc::models::dml {
class DmlBackend;
}

namespace rvc::pipeline {

/// 实时引擎构造参数（对应 VST worker 的 config.json + 宿主采样率）。
struct RealtimeConfig {
    int sample_rate = 48000;  ///< 宿主采样率
    double block_ms = 100.0;
    double crossfade_ms = 40.0;
    double extra_ms = 2000.0;
    torch::Device device = torch::kCPU;  ///< 模型已由调用方 to(device[, dtype])
    /// 可选 faiss 索引（added_*.index）；index_rate != 0 时使用。
    std::shared_ptr<const index::FaissIndex> index;
    /// Optional DirectML HuBERT/RMVPE sessions. Realtime net_g keeps its native crop semantics.
    std::shared_ptr<models::dml::DmlBackend> directml_features;
    /// CUDA Graph：仅在 CUDA 设备上生效（CPU 忽略；需要 RVC_WITH_CUDA 构建）。
    /// 缓存 hubert extract 与 net_g 实时推理；capture 失败时自动回退 eager。
    bool use_cuda_graphs = false;
    /// 可选 FCPE TorchScript 路径；含 f0 的模型首次选择 FCPE 时加载。
    std::filesystem::path fcpe_path;
};

/// 每次 process 的参数（对应共享内存里的 VST 参数区）。
struct RealtimeParams {
    float pitch = 12.0F;     ///< 半音移调（f0_up_key）
    float formant = 0.0F;    ///< 共振峰偏移（半音）
    float index_rate = 0.0F;
    float rms_mix = 0.5F;
    float threshold = -60.0F;
    /// f0 方法（与 RVCRealtimeVST 插件/共享内存协议一致）：
    ///   0 = rmvpe（默认）、1 = fcpe、2 = pm（Praat AC，rtrvc 实时参数）。
    /// 与 RVCRealtime.cpp:156 的 InitEnum("F0 Method", 0, {"RMVPE","FCPE","PM"}) 对应。
    std::int32_t f0_method = 0;
};

/// 实时 pm（Praat AC）f0 结果。
struct RealtimeF0 {
    std::vector<std::int64_t> coarse;  ///< 1..255 粗量化桶（get_f0_post）
    std::vector<float> fine;      ///< Hz（清音帧已线性插值，并按 2^(key_shift/12) 移调）
};

/// 官方 infer/rtrvc.py::RVC.get_f0 的 pm 分支（逐行对齐，含 get_f0_post）：
///   x = 16 kHz host 缓冲（调用方取最后 block_frame_16k + 800 个采样）
///   p_len = len(x) // 160 + 1
///   l_pad = ceil(1.5 / 65 * 16000) = 370，r_pad = l_pad + 1 = 371（np.pad 零填充）
///   parselmouth Sound(x_pad, 16000).to_pitch_ac(time_step=0.01, voicing_threshold=0.6,
///                                               pitch_floor=65, pitch_ceiling=1100)
///   帧数不足 p_len 时尾部补 0；截到 p_len；清音帧线性插值；f0 *= 2^(key_shift/12)
///   get_f0_post：1127*ln(1+f0/700) → [1,255] 线性映射 → round（torch.round = half-to-even）
/// 注意：官方 rtrvc 的实时 pm 与离线 pipeline 的 pm 参数不同（floor 65 vs 50、逐块 pad）。
/// 计算在 CPU（Praat 同款 double ACF + float32 后处理），返回 host 向量。
RealtimeF0 realtime_pm_f0(const std::vector<float>& audio_16k, double key_shift);

/// 随机噪声提供者：生产用默认实现（torch::randn_like），测试注入固定序列。
///
/// 调用顺序与 Python 的 torch.randn_like 完全一致：每次 net_g 推理先 z 噪声
/// （形状 [1, inter_channels, T']），再 SineGen 谐波源噪声（形状 [1, T*upp, 1]）。
/// 入参 tensor 已带目标 shape/device/dtype（fp16 模型时是 half 的 CUDA 张量，
/// 默认实现据此生成同 dtype 噪声）；返回值只需 shape 匹配，引擎会统一搬到模型的
/// device/dtype（fp16 模型下最终是 half）。
class NoiseProvider {
 public:
    virtual ~NoiseProvider() = default;
    virtual torch::Tensor randn_like(const torch::Tensor& tensor) = 0;
};

class RealtimeEngine {
 public:
    /// hubert / synthesizer / rmvpe 必须存活到引擎析构，且已 to(config.device[, dtype])。
    /// fp16 由调用方把模型 to(device, torch::kFloat16) 决定，引擎按 synthesizer_.dtype() 适配。
    /// noise 为 nullptr 时使用内部 torch::randn_like（按模型 dtype 生成）。
    RealtimeEngine(const models::HubertModel& hubert,
                   const models::Synthesizer& synthesizer,
                   const models::Rmvpe& rmvpe,
                   RealtimeConfig config,
                   NoiseProvider* noise = nullptr);
    ~RealtimeEngine();

    /// 用一段 220 Hz 探测音预热（首次推理会分配/预热算子），随后把流式状态清零。
    /// 参考实现里 prewarm 之后输入/输出/缓存全为 0，因此 C++ 零初始化即等价；
    /// 是否调用 prewarm 不影响数值结果。
    void prewarm();

    /// 处理一个宿主采样率音频块（frames 必须等于 block_frame()）。
    /// input/output 都是宿主内存 float32，长度 block_frame()；原地无关（可分同一缓冲）。
    void process(const float* input, float* output, std::size_t frames, const RealtimeParams& params);

    int sample_rate() const;
    int block_frame() const;
    /// 引擎适配用的模型 dtype（= synthesizer_.dtype()，load 后默认 float32）。
    torch::ScalarType model_dtype() const;
    /// CUDA Graph 是否实际生效（use_cuda_graphs=true、CUDA 设备、且两段 graph 都已捕获成功；
    /// 首次 process（prewarm）之后才有意义）。
    bool using_cuda_graphs() const;
    /// 上报给宿主的算法时延：2 × block_frame（与 RVCRealtimeVST 的 WorkerClient 一致）。
    int latency_frames() const;
    int sola_buffer_frame() const;

    // ---- 以下为 Python RVCStreamEngine 同名属性的只读查询（测试/worker 用）----
    int crossfade_frame() const;
    int sola_search_frame() const;
    int extra_frame() const;
    int block_frame_16k() const;
    int return_length() const;
    int skip_head() const;

    RealtimeEngine(RealtimeEngine&&) noexcept;
    RealtimeEngine& operator=(RealtimeEngine&&) noexcept;
    RealtimeEngine(const RealtimeEngine&) = delete;
    RealtimeEngine& operator=(const RealtimeEngine&) = delete;

 private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace rvc::pipeline

namespace rvc::pipeline {

using DeviceIndex = c10::DeviceIndex;

struct SeparationPreset {
    std::string_view id, weights, config, primary_suffix, residual_suffix;
    int batch, overlap;
    std::string_view model_type;
};

std::span<const SeparationPreset> separation_presets();

struct SeparationRequest {
    std::filesystem::path input, output, primary, secondary, weights, config;
    std::filesystem::path models = "assets/pymss_weights";
    std::string device = "cpu", preset_id;
    io::AudioFormat format = io::AudioFormat::Wav;
    int bitrate = 320, overlap = -1, batch = 0;
    std::vector<std::filesystem::path> inputs;
    bool tta = false;
    bool save_as_folder = false;
    int wav_bits = 32, flac_bits = 24;
    std::optional<int> chunk_samples;
    std::optional<bool> standardize;
    bool normalize_outputs = false;
    models::LegacyDemixOptions legacy;
    models::VrInferenceOptions vr;
    std::optional<int> stem_batch_size;
    std::optional<std::string> mask_mode;
    std::optional<std::string> cuda_attention_backend;
    std::vector<int> cuda_device_ids;
    std::optional<std::string> model_dtype;
    bool pymss_config = false;
};

struct SeparationResult {
    std::size_t total = 0, completed = 0, failed = 0;
    bool cancelled = false;
};

struct SeparationProgress {
    std::size_t processed, total;
    std::string message;
    bool error = false;
    float file_fraction = 0.0f;
};

SeparationResult separate_audio(const SeparationRequest& request, std::stop_token stop = {},
    const std::function<void(SeparationProgress)>& progress = {});

} // namespace rvc::pipeline

}
