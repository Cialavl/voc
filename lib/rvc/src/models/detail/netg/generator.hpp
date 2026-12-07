#pragma once

// dec：infer/module/models.py::GeneratorNSF（if_f0=1）/ Generator（if_f0=0）
//   SineGen 谐波源（harmonic_num=0）→ noise_convs 注入 → [12,10,2,2] 转置卷积上采样
//   → 12 × ResBlock1 → conv_post / tanh。

#include "common.hpp"
#include "rvc/models/dml/decoder.hpp"
#include "rvc/models/synthesizer_config.hpp"

#include <array>
#include <optional>
#include <vector>

namespace rvc::models::detail::netg {

/// modules.py::ResBlock1（resblock="1"）：3 组 (convs1[i], convs2[i])。
struct ResBlock1Params {
    std::array<Conv1dParams, 3> convs1;
    std::array<Conv1dParams, 3> convs2;
};

class Generator {
 public:
    static Generator load(const WeightMap& weights, const SynthesizerConfig& config);

    /// x: [b, inter_channels, T]；f0: [b, T]（NSF 必需）；g: [b, gin, 1]；
    /// source_noise: SineGen 的 randn_like 结果（[b, T*upp, 1]），未定义时内部随机；
    /// n_res: 实时路径的帧数对齐（return_length2）。
    torch::Tensor forward(const torch::Tensor& x,
                          const std::optional<torch::Tensor>& f0,
                          const std::optional<torch::Tensor>& g,
                          const torch::Tensor& source_noise,
                          std::optional<int64_t> n_res,
                          const dml::Decoder* decoder = nullptr) const;

    std::string decoder_graph() const;
    bool has_conditioning() const { return cond_.weight.defined(); }

    /// 把 dec 的全部参数迁移到 device 并转换成 dtype（fp32/fp16）。
    void to(torch::Device device, torch::ScalarType dtype);

    /// 当前参数 dtype（只读；load 后默认 float32）。
    torch::ScalarType dtype() const { return dtype_; }

 private:
    bool nsf_ = true;
    int64_t num_kernels_ = 0;
    int64_t num_upsamples_ = 0;
    int64_t upp_ = 1;
    int64_t sampling_rate_ = 0;
    Conv1dParams conv_pre_;
    Conv1dParams cond_;
    std::vector<ConvTranspose1dParams> ups_;
    std::vector<Conv1dParams> noise_convs_;
    std::vector<ResBlock1Params> resblocks_;
    Conv1dParams conv_post_;
    LinearParams l_linear_;
    /// 参数 dtype；SineGen 的相位/窗计算保持 float32（精度敏感），输出再 cast 回来。
    torch::ScalarType dtype_ = torch::kFloat32;
};

}  // namespace rvc::models::detail::netg
