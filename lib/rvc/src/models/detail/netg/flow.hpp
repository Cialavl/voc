#pragma once

// flow reverse：infer/module/models.py::ResidualCouplingBlock
//   4 × (ResidualCouplingLayer(mean_only=True) + Flip)，反向推理时按相反顺序执行；
//   ResidualCouplingLayer 内部的 WN 见 infer/module/modules.py::WN。

#include "common.hpp"
#include "rvc/models/synthesizer_config.hpp"

#include <optional>
#include <vector>

namespace rvc::models::detail::netg {

/// modules.py::WN（kernel_size=5, dilation_rate=1, n_layers=3, gin_channels=256）
struct WnParams {
    Conv1dParams cond_layer;  ///< [2*hidden*n_layers, gin, 1]
    std::vector<Conv1dParams> in_layers;
    std::vector<Conv1dParams> res_skip_layers;
    int64_t hidden_channels = 0;
};

/// modules.py::ResidualCouplingLayer（mean_only=True）
struct ResidualCouplingLayerParams {
    Conv1dParams pre;   ///< [hidden, half, 1]
    Conv1dParams post;  ///< [half, hidden, 1]
    WnParams wn;
    int64_t channels = 0;
    int64_t half_channels = 0;
};

class ResidualCouplingBlock {
 public:
    static ResidualCouplingBlock load(const WeightMap& weights, const SynthesizerConfig& config);
    std::string directml_graph() const;

    /// reverse=True 的前向（infer / 实时路径共用）。
    torch::Tensor reverse(const torch::Tensor& x,
                          const torch::Tensor& x_mask,
                          const std::optional<torch::Tensor>& g) const;

    /// 把 flow 的全部参数迁移到 device 并转换成 dtype（fp32/fp16）。
    void to(torch::Device device, torch::ScalarType dtype);

 private:
    std::vector<ResidualCouplingLayerParams> flows_;
};

/// modules.py::WN.forward
torch::Tensor wn_forward(const WnParams& params,
                         const torch::Tensor& x,
                         const torch::Tensor& x_mask,
                         const std::optional<torch::Tensor>& g);

}  // namespace rvc::models::detail::netg
