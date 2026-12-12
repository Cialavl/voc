module;
#include <torch/types.h>

export module voc.models.apollo.apollo;
import std;

export extern "C++" {

namespace rvc::models {
class Apollo {
public:
    using Weights = std::unordered_map<std::string,torch::Tensor>;
    Apollo(const Weights& weights, std::int64_t fft);
    torch::Tensor forward(const torch::Tensor& wave) const;
private:
    const Weights& weights_;
    std::vector<std::int64_t> bands_;
    std::int64_t fft_, layers_{};
    torch::Tensor window_;
    struct PackedProjection {
        torch::Tensor norm, weight, bias;
        torch::Tensor apply(const torch::Tensor& input) const;
    };
    std::int64_t prefix_count_{};
    PackedProjection input_prefix_, output_prefix_;
    torch::Tensor normalize(const torch::Tensor& x, const std::string& prefix) const;
    torch::Tensor pointwise(const torch::Tensor& x, const std::string& prefix) const;
    torch::Tensor band_attention(const torch::Tensor& x, const std::string& prefix) const;
    torch::Tensor temporal_conv(torch::Tensor x, const std::string& prefix) const;
};
}

}
