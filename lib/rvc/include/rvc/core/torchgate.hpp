#pragma once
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
#include <torch/torch.h>

#include <cstdint>
#include <memory>
#include <optional>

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
        int64_t n_movemean_nonstationary = 20;
        double prop_decrease = 1.0;
        int64_t n_fft = 1024;
        /// 官方 win_length=None → n_fft；这里 nullopt 表示 None。
        std::optional<int64_t> win_length;
        /// 官方 hop_length=None → win_length // 4；这里 nullopt 表示 None。
        std::optional<int64_t> hop_length;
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
    int64_t n_fft() const;
    int64_t win_length() const;
    int64_t hop_length() const;
    double prop_decrease() const;
    bool nonstationary() const;
    /// 平滑滤波器 [1, 1, n_freq, n_time]（CPU float32）；无平滑时返回空张量。
    torch::Tensor smoothing_filter() const;

 private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace rvc::core
