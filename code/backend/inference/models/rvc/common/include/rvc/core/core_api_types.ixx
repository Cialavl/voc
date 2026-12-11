module;
#include <torch/types.h>

export module rvc.core.api;
import std;

export extern "C++" {

namespace rvc::core {

/// 单声道音频（float32，范围约 [-1, 1]）。
struct Audio {
    int sample_rate = 0;
    torch::Tensor samples;  // [N] float32, CPU
};

/// 读 WAV（PCM 16/24/32-bit、IEEE float 32/64、WAVE_FORMAT_EXTENSIBLE），多声道平均成单声道。
std::expected<Audio, std::string> load_wav(const std::filesystem::path& path);

/// 读任意受支持的音频输入（单声道 float32、保持源采样率）：
///   - `.wav` / `.wave`（大小写不敏感）：**完全走 load_wav**，行为/数值与以前逐位一致；
///   - 其它扩展名（mp3/flac/m4a/aac/wma 等）：Windows Media Foundation 解码
///     （动态加载 mfplat/mfreadwrite，不新增链接依赖；见 src/core/audio_decode.cpp）。
/// 失败返回可读错误（路径 + 原因 + 处理建议）。WAV 路径不依赖 Media Foundation。
std::expected<Audio, std::string> load_audio(const std::filesystem::path& path);

/// 保留声道的音频输入，samples 为 [channels, frames]。
std::expected<Audio, std::string> load_wav_channels(const std::filesystem::path& path);
std::expected<Audio, std::string> load_audio_channels(const std::filesystem::path& path);

/// 该路径是否按 WAV 解码（扩展名 .wav / .wave，大小写不敏感）。
bool is_wav_input(const std::filesystem::path& path);

/// Media Foundation 运行库是否可用（WAV 解码不需要；用于日志/诊断/测试）。
bool media_foundation_available();

/// 写 16-bit PCM WAV（单声道）。样本量化口径与官方 Python 推理一致
/// （见 pcm16_quantize_like_python），不再做 clamp+lround。
std::expected<void, std::string> save_wav_pcm16(const std::filesystem::path& path,
                                                const torch::Tensor& samples,
                                                int sample_rate);

/// 官方推理输入峰值归一化（infer/vc/modules.py:243-245 vc_single）：
/// peak = max(|x|) / ceiling，peak > 1 时整体除以 peak（即峰值压到 ceiling）；
/// 否则原样返回（不做提升）。输入输出都是 float32。
torch::Tensor normalize_input_peak(const torch::Tensor& samples, double ceiling = 0.95);

/// 官方推理输出量化（infer/vc/pipeline.py:402-406）：
/// peak 超过 0.99 时整体缩放，使最大值恰为 0.99；再 ×32768（缩放后整数倍更小）
/// 并向零截断成 int16。返回 [N] int16（CPU），用于 WAV 落盘与对拍。
torch::Tensor pcm16_quantize_like_python(const torch::Tensor& samples);

/// 高质量窗口 sinc 重采样（Blackman 窗，半径 16）。不追求与 soxr 逐位一致，
/// 用于 CLI 的输入输出采样率变换；对齐测试用 16 kHz 数据不经过这里。
std::expected<Audio, std::string> resample(const Audio& audio, int target_sample_rate);

/// 官方离线变声入口的 16 kHz 解码滤波器，包括首尾镜像与刷新长度。
std::expected<Audio, std::string> resample_inference_input(const Audio& audio);

/// RVC 预处理里的高通：5 阶 Butterworth 48 Hz @16 kHz + scipy 同款 filtfilt（零相位）。
/// 系数与 filtfilt 行为按 scipy.signal.butter(N=5, Wn=48, fs=16000) 固定内嵌。
torch::Tensor highpass_48hz(const torch::Tensor& samples);

std::vector<float> to_vector(const torch::Tensor& tensor);
torch::Tensor from_vector(const std::vector<float>& values, std::int64_t device_index_unused = 0);

}  // namespace rvc::core

namespace rvc::core {

/// CUDA Graph 缓存：对固定形状/设备/类型的调用序列捕获一次，之后按 key 重放。
///
/// 用法（仅 CUDA）：
///   CudaGraphCache cache;
///   auto output = cache.run("netg", inputs, [&](const std::vector<torch::Tensor>& static_inputs) {
///       return synthesizer->infer(static_inputs[0], ...);
///   });
///
/// 约定：
///   - inputs 的 shape/dtype/device 必须稳定（同一 key 首次调用时确定）；
///   - 首次调用会先 warmup 再在独立 stream 上捕获（一次性开销），之后只 replay；
///   - 返回值的 clone（独立内存），调用方可以安全持有；
///   - 捕获期间不要做 host 同步（.item()/cudaMemcpy 等）；
///   - 内部有随机算子（randn）时捕获会把随机数固化；需要随机性的路径请把噪声作为 input 传入。
///
/// 非 CUDA 构建下调用会抛 std::runtime_error。
class CudaGraphCache {
 public:
    using Function = std::function<torch::Tensor(const std::vector<torch::Tensor>&)>;

    /// 最多保留 max_entries 个捕获，优先淘汰最久未使用的项。
    explicit CudaGraphCache(std::size_t max_entries = 9);
    ~CudaGraphCache();
    CudaGraphCache(CudaGraphCache&&) noexcept;
    CudaGraphCache& operator=(CudaGraphCache&&) noexcept;
    CudaGraphCache(const CudaGraphCache&) = delete;
    CudaGraphCache& operator=(const CudaGraphCache&) = delete;

    torch::Tensor run(const std::string& key,
                      const std::vector<torch::Tensor>& inputs,
                      const Function& function);

    void clear();
    bool contains(const std::string& key) const;

 private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace rvc::core

namespace rvc::core {

torch::Tensor resample_decoder_mono(const torch::Tensor& samples, int rate, int target_rate);

}  // namespace rvc::core

// TorchGate 谱减降噪——官方 tools/torchgate/torchgate.py:8-285 的 C++ 移植。
//
// 对应关系（逐段）：
//   __init__                → TorchGate::TorchGate（缓冲/平滑滤波器在构造期生成）
//   _generate_mask_smoothing_filter → Impl::generate_mask_smoothing_filter
//   _stationary_mask        → Impl::stationary_mask
//   _nonstationary_mask     → Impl::nonstationary_mask
//   forward(x, xn)          → TorchGate::forward（STFT → mask → 平滑 → ISTFT）
//   tools/torchgate/utils.py 的 amp_to_db / temperature_sigmoid / linspace → 本实现的匿名命名空间
//
// 官方默认参数（torchgate.py:33-47）：
//   nonstationary=False、n_std_thresh_stationary=1.5、n_thresh_nonstationary=1.3、
//   temp_coeff_nonstationary=0.1、n_movemean_nonstationary=20、prop_decrease=1.0、
//   n_fft=1024、win_length=None(=n_fft)、hop_length=None(=win_length//4)、
//   freq_mask_smooth_hz=500、time_mask_smooth_ms=50。
//
// 用法（官方 realtime_gui.py:680-682 / 806-850）：
//   TorchGate(sr=设备采样率, n_fft=4*zc, prop_decrease=0.9)，zc = sr/100；
//   输入降噪：tg(最近 sola+block 段, 整个输入缓冲) 再与 nr_buffer 交叉淡化；
//   输出降噪：tg(推理输出窗, 输出历史缓冲)。
//
// 设备/dtype：内部 STFT/ISTFT/mask 计算在 float32 上做（与官方实时路径一致——官方
// realtime_gui 的 input_wav/output_buffer 都是 float32）；传入 float16 张量时先升到
// float32、算完再降回原 dtype（CUDA 的 istft 需要 float32 复数谱）。
// 线程模型：非线程安全（与官方模块一致，单推理线程使用）。

namespace rvc::models::dml { class DmlBackend; }

namespace rvc::core {

class TorchGate {
 public:
    /// 官方 __init__ 参数（除 sr 外全部有官方默认值）。
    struct Options {
        bool nonstationary = false;
        double n_std_thresh_stationary = 1.5;
        double n_thresh_nonstationary = 1.3;
        double temp_coeff_nonstationary = 0.1;
        std::int64_t n_movemean_nonstationary = 20;
        double prop_decrease = 1.0;
        std::int64_t n_fft = 1024;
        /// 官方 win_length=None → n_fft；这里 nullopt 表示 None。
        std::optional<std::int64_t> win_length;
        /// 官方 hop_length=None → win_length // 4；这里 nullopt 表示 None。
        std::optional<std::int64_t> hop_length;
        /// 官方 freq_mask_smooth_hz=500；nullopt = None（不做频率方向平滑）。
        std::optional<double> freq_mask_smooth_hz = 500.0;
        /// 官方 time_mask_smooth_ms=50；nullopt = None（不做时间方向平滑）。
        std::optional<double> time_mask_smooth_ms = 50.0;
    };

    /// sr 为输入信号采样率；参数非法（prop_decrease 越界 / 平滑宽度小于一个 bin）时抛
    /// std::invalid_argument（与官方 assert / ValueError 对应）。
    explicit TorchGate(int sample_rate, Options options = {});
    ~TorchGate();
    void enable_directml(models::dml::DmlBackend& backend);

    TorchGate(TorchGate&&) noexcept;
    TorchGate& operator=(TorchGate&&) noexcept;
    TorchGate(const TorchGate&) = delete;
    TorchGate& operator=(const TorchGate&) = delete;

    /// 官方 forward(x, xn=None)：
    ///   x  [B, N] 输入波形（float32/float16，CPU/CUDA 均可）；
    ///   xn [B, M] 可选噪声参考（用于静态噪声估计；官方默认 None → 用 x 自身谱）。
    /// 返回 [B, hop_length * (frames - 1)]（center=True 的 ISTFT 长度，
    /// 官方同款；N 为 hop 整数倍时等于 N）。
    torch::Tensor forward(const torch::Tensor& x,
                          const std::optional<torch::Tensor>& xn = std::nullopt) const;

    int sample_rate() const;
    std::int64_t n_fft() const;
    std::int64_t win_length() const;
    std::int64_t hop_length() const;
    double prop_decrease() const;
    bool nonstationary() const;
    /// 平滑滤波器 [1, 1, n_freq, n_time]（CPU float32）；无平滑时返回空张量。
    torch::Tensor smoothing_filter() const;

 private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace rvc::core

}
