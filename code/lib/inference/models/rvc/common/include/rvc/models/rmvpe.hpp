#pragma once

#include "rvc/io/checkpoint.hpp"

#include <torch/torch.h>

#include <expected>
#include <memory>
#include <string>
#include <vector>

namespace rvc::models {

/// RMVPE 音高提取（对应 infer/rmvpe.py 的 RMVPE 类）。
///
/// 设备/精度：
///   - load 之后默认 CPU + float32；
///   - to(device) 等价于 to(device, kFloat32)（设备迁移 + float32 权重）；
///   - to(device, dtype) 支持 kFloat32 / kFloat16；float16 仅支持 CUDA 设备
///     （CPU 上没有 half 的卷积/GRU 推理路径，会直接抛异常并说明原因）；
///   - extract_mel / hidden 的浮点输入会在内部统一转到当前 device()/dtype()，
///     返回值也在 device()/dtype() 上；decode / infer_from_audio 返回 host vector<float>。
///   - mel 前端内部固定用 float64 计算（精度需要），输出再 cast 回 dtype()。
class Rmvpe {
 public:
    /// weights 来自 assets/rmvpe/rmvpe.pt（741 个 state_dict 张量）。
    static std::expected<std::unique_ptr<Rmvpe>, std::string> load(const io::Checkpoint& weights);

    /// audio: [1, N] float32, 16 kHz → mel: [1, 128, T]（center=True，1024/160/128，htk mel）。
    /// audio 可以来自任意设备/浮点 dtype：内部统一搬到当前设备并 upcast 到 float64 计算，
    /// 返回值在 device()/dtype() 上。
    torch::Tensor extract_mel(const torch::Tensor& audio) const;

    /// mel: [1, 128, T] → salience: [1, T, 360]（帧数按 32 对齐后截断）。
    /// mel 可以来自任意设备/浮点 dtype：内部统一搬到 device() 并转为 dtype()；
    /// 返回值在 device()/dtype() 上。
    torch::Tensor hidden(const torch::Tensor& mel) const;

    /// 解码：局部平均 cents → Hz；阈值 0.03 对应 Python 的 thred。
    /// salience 可以来自任意设备/dtype（解码本身在 CPU + float64 上做数值累加，
    /// 属于允许的“解码中转”）。
    std::vector<float> decode(const torch::Tensor& hidden, float threshold = 0.03f) const;

    /// 一步到位的 f0（Hz，0 表示清音）。
    std::vector<float> infer_from_audio(const torch::Tensor& audio, float threshold = 0.03f) const;

    /// 把全部权重和内部 buffer（mel 基、hann 窗）迁移到 device，并统一转成 dtype。
    /// dtype 只允许 kFloat32 / kFloat16；kFloat16 只支持 CUDA 设备。
    /// 同一设备/精度上重复调用是幂等的（不复制）。
    /// 注意：不带 index 的 torch::kCUDA 会落到“当前 CUDA 设备”，device() 返回解析后的实际设备。
    void to(torch::Device device, torch::ScalarType dtype);

    /// 等价于 to(device, torch::kFloat32)：迁移设备并把权重转回 float32。
    /// （load 之后默认就是 CPU + float32；同一设备上重复调用是幂等的。）
    void to(torch::Device device);

    /// 当前设备（load 后默认 CPU，cuda 下带实际 index）。extract_mel / hidden 的返回值都在这个设备上。
    torch::Device device() const;

    /// 当前权重 dtype（load 后默认 kFloat32）。extract_mel / hidden 的返回值都是这个 dtype。
    torch::ScalarType dtype() const;

    ~Rmvpe();
    Rmvpe(Rmvpe&&) noexcept;
    Rmvpe& operator=(Rmvpe&&) noexcept;
    Rmvpe(const Rmvpe&) = delete;
    Rmvpe& operator=(const Rmvpe&) = delete;

 private:
    struct Impl;
    explicit Rmvpe(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace rvc::models
