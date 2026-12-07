#pragma once
#include <torch/types.h>
#include <array>
#include <string>
#include <unordered_map>

// Frequency-band encoder, dual-path BLSTM separator and mirrored decoder.
namespace rvc::models {
class ScNet {
public:
    using Weights = std::unordered_map<std::string, torch::Tensor>;
    ScNet(const Weights& weights, std::array<double,3> fractions, std::array<int64_t,3> strides,
          int64_t fft, int64_t hop, int64_t win, bool normalized, int64_t channels);
    torch::Tensor forward(const torch::Tensor& input) const;
    int64_t sources() const { return sources_; }
private:
    const Weights& weights_;
    std::array<double,3> fractions_;
    std::array<int64_t,3> strides_;
    int64_t fft_, hop_, win_, channels_, levels_{}, blocks_{}, sources_{};
    bool normalized_;
    torch::Tensor band_residual(torch::Tensor x, const std::string& prefix) const;
    torch::Tensor dual_path(torch::Tensor x, const std::string& prefix) const;
    torch::Tensor conv2(const torch::Tensor& x, const std::string& name, int64_t stride,
                        int64_t padding, bool transpose = false) const;
    torch::Tensor norm(const torch::Tensor& x, const std::string& name) const;
};
}
