#pragma once

#include <string>
#include <torch/types.h>
#include <unordered_map>
#include <vector>

namespace rvc::models {

class Bandit {
public:
  using Weights = std::unordered_map<std::string, torch::Tensor>;
  Bandit(const Weights &weights, bool v2, int64_t sample_rate, int64_t fft,
         int64_t hop, int64_t win, int64_t band_count,
         std::vector<std::string> stems, bool normalized, std::string pad_mode,
         bool weighted);
  torch::Tensor forward(const torch::Tensor &audio) const;

private:
  struct Band {
    int64_t start, bins;
    std::string norm, projection;
  };
  struct Layer {
    std::string name;
    std::vector<torch::Tensor> recurrent;
    bool gru, bidirectional;
  };
  const Weights &weights_;
  bool v2_, normalized_, weighted_;
  int64_t fft_, hop_, win_;
  std::string root_, pad_mode_;
  std::vector<std::string> stems_;
  std::vector<Band> bands_;
  std::vector<Layer> layers_;
  torch::Tensor window_;

  torch::Tensor normalize(const torch::Tensor &input,
                          const std::string &name) const;
  torch::Tensor linear(const torch::Tensor &input,
                       const std::string &name) const;
  torch::Tensor encode(const torch::Tensor &spectrum) const;
  torch::Tensor mask(const torch::Tensor &encoded,
                     const torch::Tensor &spectrum,
                     const std::string &stem) const;
};
} // namespace rvc::models
