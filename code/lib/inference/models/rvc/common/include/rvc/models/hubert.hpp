#pragma once

#include "rvc/io/checkpoint.hpp"

#include <torch/torch.h>

#include <expected>
#include <filesystem>
#include <memory>
#include <string>

namespace rvc::models {

/// HuggingFace wav2vec2/hubert 前端的 C++ 实现（对应 infer/hubert.py）。
///
///   v1: hidden_states[9] 后接 final_proj → [1, T, 256]
///   v2: last_hidden_state          → [1, T, 768]
///
/// 设备/dtype：load 后所有参数在 CPU + float32；to(device) / to(device, dtype) 把全部参数
/// 迁到目标设备（可选转 fp16，CUDA 专用）。推理时输入会先搬到该设备并转成该 dtype，
/// 返回值也在 device()/dtype() 上。to() 非线程安全，应在推理线程之外调用。
class HubertModel {
 public:
    /// weights 来自 assets/hubert_base/pytorch_model.bin（裸 state_dict，
    /// io::load_checkpoint 会把它放进 Checkpoint::metadata；也接受 {"weight": ...} 形式）；
    /// config_json 是同目录 config.json（结构参数从这里读）。
    /// 张量缺失/形状不符/配置不支持时返回错误，不抛异常。
    static std::expected<std::unique_ptr<HubertModel>, std::string> load(
        const io::Checkpoint& weights, const std::filesystem::path& config_json);

    /// audio: [N] 或 [B, N] 浮点音频（float32/float16，16 kHz，范围约 [-1, 1]）。
    /// 输入张量可以在任意设备上；内部统一搬到 device() 并转成 dtype()，
    /// 返回值在 device() 上、dtype() 上，形状 [B, T, C]
    /// （T = feature extractor 输出帧数，51200 采样 → 159 帧）：
    ///   v1=true  → [B, T, 256]（hidden_states[9] 经 final_proj）
    ///   v1=false → [B, T, 768]（last_hidden_state）
    /// 当前实现不支持 attention mask（等价于 HF 的 attention_mask=None），
    /// 多 batch 时要求等长。输入 dtype/维度/长度非法时抛 std::invalid_argument。
    torch::Tensor extract(const torch::Tensor& audio, bool v1) const;

    /// 把所有权重（以及内部 buffer）迁移到 device；默认 CPU + float32，加载后无需调用。
    /// 等价于 to(device, torch::kFloat32)（设备迁移 + float32，不改变数值）。
    /// 非线程安全，应在推理线程之外调用。
    void to(torch::Device device);

    /// 迁移到 device 并统一转换为 dtype（只允许 torch::kFloat32 / torch::kFloat16）。
    /// fp16 只支持 CUDA 设备：CPU + fp16 会抛 std::invalid_argument
    /// （CPU 上 half 的 conv/linear 内核不可用或极慢，数值也不可靠）。
    /// fp32→fp16 转换有舍入；同一 (device, dtype) 重复调用是 no-op。
    void to(torch::Device device, torch::ScalarType dtype);

    /// 当前参数所在设备（load 后默认 CPU，to() 之后随之改变）。
    torch::Device device() const;

    /// 当前参数 dtype（load 后默认 torch::kFloat32，to() 之后随之改变）。
    torch::ScalarType dtype() const;

    ~HubertModel();
    HubertModel(HubertModel&&) noexcept;
    HubertModel& operator=(HubertModel&&) noexcept;
    HubertModel(const HubertModel&) = delete;
    HubertModel& operator=(const HubertModel&) = delete;

 private:
    struct Impl;
    explicit HubertModel(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace rvc::models
