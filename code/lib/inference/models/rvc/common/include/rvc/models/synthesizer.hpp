#pragma once

#include "rvc/io/checkpoint.hpp"
#include "rvc/models/synthesizer_config.hpp"
#include "rvc/models/dml/decoder.hpp"

#include <torch/torch.h>

#include <expected>
#include <memory>
#include <optional>
#include <string>

namespace rvc::models {

/// RVC 生成器（SynthesizerTrnMs*NSFsid / *_nono）的 C++ 推理实现。
///
/// 与 Python 的对应关系：
///   infer/module/models.py::SynthesizerTrnMs256NSFsid.infer
///   infer/module/models.py::SynthesizerTrnMs768NSFsid.infer
/// 权重由 io::load_checkpoint 读出；weight_norm 的 weight_g/weight_v 在 load 时折叠。
///
/// 设备/dtype：load 后所有权重在 CPU + float32；to(device) / to(device, dtype) 迁移全部
/// 参数（fp16 只允许 CUDA，CPU + fp16 直接抛 std::invalid_argument）。推理时浮点输入会先
/// 搬到 device() 并转成 dtype()（f0/nsff0 是 SineGen 的相位输入，精度敏感，保持 float32，
/// 与 Python fp16 参考一致），整数输入（pitch/sid/lengths）保持 int64；返回值在
/// device() 上、dtype() 上。to() 非线程安全，应在推理线程之外调用。
class Synthesizer {
 public:
    struct InferOptions {
        /// 实时路径：跳过的特征帧数（对应 Python infer 的 skip_head）
        std::optional<int64_t> skip_head;
        /// 实时路径：dec 输出帧数（return_length）
        std::optional<int64_t> return_length;
        /// 实时路径：dec 的 n_res（return_length2）
        std::optional<int64_t> return_length2;
        /// 测试用：显式给出 z 噪声（[1, inter_channels, T]，对应 Python 的 randn_like）；
        /// 未定义时使用内部 randn。提供时必须已在模型 device()/dtype() 上（不自动搬；
        /// 形状/设备类型/dtype 不符会抛 std::invalid_argument）。
        torch::Tensor noise;
        /// 测试用：显式给出谐波源噪声（[1, n_frames*upp, 1]，对应 SineGen 里的
        /// randn_like(sine_waves)）；未定义时使用内部 randn。必须与模型同 device，
        /// dtype 可为 float32 或模型 dtype，SineGen 统一用 float32 计算。
        torch::Tensor source_noise;
        const dml::SynthNetworks* directml = nullptr;
    };

    static std::expected<std::unique_ptr<Synthesizer>, std::string> load(const io::Checkpoint& checkpoint);

    /// 离线推理：phone [1, T, in_ch]（浮点，可来自任意设备/dtype），pitch [1, T] int64，
    /// nsff0 [1, T] float32（SineGen 相位，保持 float32），sid [1] int64。
    /// 若 if_f0 == 0（nono 模型），pitch/nsff0 不参与计算，可传空张量。
    /// 返回值在 device() 上、dtype() 上。
    torch::Tensor infer(const torch::Tensor& phone,
                        const torch::Tensor& phone_lengths,
                        const torch::Tensor& pitch,
                        const torch::Tensor& nsff0,
                        const torch::Tensor& sid,
                        const InferOptions& options = {}) const;

    /// 逐阶段推理结果（对齐测试 / 诊断用，与 Python infer 的中间量一一对应）。
    struct Stages {
        torch::Tensor m_p;     ///< enc_p 均值 [1, inter_channels, T']
        torch::Tensor logs_p;  ///< enc_p 对数方差 [1, inter_channels, T']
        torch::Tensor z_p;     ///< flow 输入 [1, inter_channels, T']
        torch::Tensor z;       ///< flow reverse 输出 [1, inter_channels, T']
        torch::Tensor x_mask;  ///< 帧掩码 [1, 1, T']
        torch::Tensor audio;   ///< dec 输出 [1, 1, T' * hop_length]
    };

    /// 与 infer() 完全相同的前向，但返回全部中间阶段（测试/逐层对齐用）。
    /// 语义与 Python SynthesizerTrnMs*NSFsid.infer 一致。
    Stages infer_stages(const torch::Tensor& phone,
                        const torch::Tensor& phone_lengths,
                        const torch::Tensor& pitch,
                        const torch::Tensor& nsff0,
                        const torch::Tensor& sid,
                        const InferOptions& options = {}) const;

    /// 把模型全部参数（weight_norm 折叠后的权重）迁移到 device。
    /// load 之后默认在 CPU；GPU 推理前调用 to(torch::kCUDA)。
    /// 等价于 to(device, torch::kFloat32)（设备迁移 + float32，不改变数值）。
    void to(torch::Device device);

    /// 迁移到 device 并统一转换为 dtype（只允许 torch::kFloat32 / torch::kFloat16）。
    /// fp16 只支持 CUDA 设备：CPU + fp16 会抛 std::invalid_argument（CPU 上 half 的
    /// conv/linear/embedding 内核不可用或极慢，数值也不可靠）。
    /// fp32→fp16 转换有舍入；同一 (device, dtype) 重复调用是 no-op。
    void to(torch::Device device, torch::ScalarType dtype);

    /// 当前模型所在设备（load 后默认 CPU）。
    torch::Device device() const;

    /// 当前参数 dtype（load 后默认 torch::kFloat32，to() 之后随之改变）。
    torch::ScalarType dtype() const;

    const SynthesizerConfig& config() const;
    dml::SynthNetworks directml_networks(dml::DmlBackend& backend) const;
    ~Synthesizer();
    Synthesizer(Synthesizer&&) noexcept;
    Synthesizer& operator=(Synthesizer&&) noexcept;
    Synthesizer(const Synthesizer&) = delete;
    Synthesizer& operator=(const Synthesizer&) = delete;

 private:
    struct Impl;
    explicit Synthesizer(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace rvc::models
