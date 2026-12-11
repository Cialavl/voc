module;
#include <torch/types.h>

export module voc.models.scnet.scnet;
import std;

export extern "C++" {

// Frequency-band encoder, dual-path BLSTM separator and mirrored decoder.
namespace rvc::models {
class ScNet {
public:
    using Weights = std::unordered_map<std::string, torch::Tensor>;
    ScNet(const Weights& weights, std::array<double,3> fractions, std::array<std::int64_t,3> strides,
          std::int64_t fft, std::int64_t hop, std::int64_t win, bool normalized, std::int64_t channels);
    torch::Tensor forward(const torch::Tensor& input) const;
    std::int64_t sources() const { return sources_; }
private:
    const Weights& weights_;
    std::array<double,3> fractions_;
    std::array<std::int64_t,3> strides_;
    std::int64_t fft_, hop_, win_, channels_, levels_{}, blocks_{}, sources_{};
    bool normalized_;
    torch::Tensor band_residual(torch::Tensor x, const std::string& prefix) const;
    torch::Tensor dual_path(torch::Tensor x, const std::string& prefix) const;
    torch::Tensor conv2(const torch::Tensor& x, const std::string& name, std::int64_t stride,
                        std::int64_t padding, bool transpose = false) const;
    torch::Tensor norm(const torch::Tensor& x, const std::string& name) const;
};
}

}
