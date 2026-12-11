module;
#include <torch/types.h>

export module voc.models.demucs.htdemucs.htdemucs;
import std;

export extern "C++" {

namespace rvc::models {

struct HTDemucsConfig {
  std::int64_t fft, stride, heads, norm_groups, subbands, sources;
  double freq_embedding, embedding_scale, max_period, position_scale;
  bool legacy_hybrid = false, legacy_padding = false;
  std::int64_t time_stride = 2;
  std::vector<double> split_ratios;
};

class DemucsLayers {
public:
  using Weights = std::unordered_map<std::string, torch::Tensor>;

protected:
  explicit DemucsLayers(const Weights &weights) : weights_(weights) {}
  using Tensor = torch::Tensor;
  const Weights &weights_;
  Tensor convolution(const Tensor &x, const std::string &name, std::int64_t stride,
                     std::int64_t pad, bool transpose = false) const;
  Tensor group(const Tensor &x, const std::string &name, std::int64_t groups) const;
  Tensor dconv(Tensor x, const std::string &name) const;

private:
  Tensor recurrent(const Tensor &input, const std::string &name) const;
  Tensor local_attention(const Tensor &x, const std::string &name) const;
};

class HTDemucs : private DemucsLayers {
public:
  using DemucsLayers::Weights;
  HTDemucs(const Weights &weights, HTDemucsConfig config);
  torch::Tensor forward(const torch::Tensor &wave) const;

private:
  HTDemucsConfig config_;
  std::int64_t depth_{}, transformer_depth_{}, time_depth_{};
  Tensor window_;
  Tensor norm(const Tensor &x, const std::string &name) const;
  Tensor encode(Tensor x, const std::string &name, const Tensor &inject = {},
                bool band = false) const;
  Tensor decode(Tensor x, const Tensor &skip, const std::string &name,
                std::int64_t length, bool last, Tensor *pre = nullptr,
                bool band = false) const;
  void hybrid_layers(Tensor &x, Tensor &time) const;
  Tensor transformer_layer(const Tensor &x, const Tensor &other,
                           const std::string &name) const;
  void transform(Tensor &x, Tensor &time) const;
};
} // namespace rvc::models

}
