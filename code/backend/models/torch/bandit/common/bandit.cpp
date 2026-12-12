module;
#include <torch/types.h>

#include <ATen/Functions.h>
#include <cmath>

module voc.models.bandit.common.bandit;
import std;

extern "C++" {
namespace rvc::models {
using torch::Tensor;

Bandit::Bandit(const Weights &weights, bool v2, int64_t sample_rate,
               int64_t fft, int64_t hop, int64_t win, int64_t band_count,
               std::vector<std::string> stems, bool normalized,
               std::string pad_mode, bool weighted)
    : weights_(weights), v2_(v2), normalized_(normalized), weighted_(weighted),
      fft_(fft), hop_(hop), win_(win), root_(v2 ? "" : "bsrnn."),
      pad_mode_(std::move(pad_mode)), stems_(std::move(stems)) {
  if (band_count < 2 || stems_.empty())
    throw std::invalid_argument("Invalid Bandit configuration");
  const double bin_hz = static_cast<double>(sample_rate) / fft;
  const auto midi = [](double hz) {
    return 69.0 + 12.0 * std::log2(hz / 440.0);
  };
  const double first = std::max(0.0, midi(bin_hz)),
               last = midi(sample_rate * 0.5);
  const double ratio = std::exp2(std::log2(fft * 0.5) / band_count);
  for (int64_t i = 0; i < band_count; ++i) {
    const double note = first + (last - first) * i / (band_count - 1);
    const double center = 440.0 * std::exp2((note - 69.0) / 12.0) / bin_hz;
    const auto start =
        i == 0 ? 0 : static_cast<int64_t>(std::floor(center / ratio));
    const auto end = std::min(
        fft / 2 + 1, static_cast<int64_t>(std::ceil(center * ratio)) + 1);
    const auto prefix =
        root_ + "band_split.norm_fc_modules." + std::to_string(i);
    Band band{start, end - start, prefix + (v2 ? ".combined.0" : ".norm"),
              prefix + (v2 ? ".combined.1" : ".fc")};
    if (weights.at(band.norm + ".weight").numel() != 2 * band.bins)
      throw std::invalid_argument(
          "Bandit frequency range disagrees with weights at band " +
          std::to_string(i));
    bands_.push_back(std::move(band));
  }
  const auto base = root_ + "tf_model.seqband.";
  for (int64_t index = 0;; index += v2 ? 2 : 1) {
    auto name = base + std::to_string(index);
    if (!weights.contains(name + ".norm.weight"))
      break;
    const auto rnn = name + ".rnn.";
    const auto &hidden = weights.at(rnn + "weight_hh_l0");
    const auto gates = hidden.size(0) / hidden.size(1);
    if (gates != 3 && gates != 4)
      throw std::invalid_argument("Unsupported Bandit recurrent layer");
    Layer layer{
        name, {}, gates == 3, weights.contains(rnn + "weight_hh_l0_reverse")};
    for (const std::string suffix : {"", "_reverse"}) {
      if (!suffix.empty() && !layer.bidirectional)
        break;
      for (const auto *key :
           {"weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0"})
        layer.recurrent.push_back(weights.at(rnn + key + suffix));
    }
    layers_.push_back(std::move(layer));
  }
  if (layers_.empty() || layers_.size() % 2)
    throw std::invalid_argument("Incomplete Bandit time/frequency layers");
  window_ = weights.at("stft.window");
  if (window_.numel() != win_)
    throw std::invalid_argument(
        "Bandit STFT window size differs from configuration");
}

Tensor Bandit::normalize(const Tensor &input, const std::string &name) const {
  return at::layer_norm(input, {input.size(-1)}, weights_.at(name + ".weight"),
                        weights_.at(name + ".bias"), 1e-5);
}

Tensor Bandit::linear(const Tensor &input, const std::string &name) const {
  return at::linear(input, weights_.at(name + ".weight"),
                    weights_.at(name + ".bias"));
}

Tensor Bandit::encode(const Tensor &spectrum) const {
  // v1 concatenates real and imaginary subbands. v2 interleaves them bin by
  // bin.
  const auto real = at::view_as_real(spectrum).permute({0, 2, 1, 3});
  std::vector<Tensor> projected;
  for (const auto &band : bands_) {
    auto part = real.narrow(2, band.start, band.bins);
    if (!v2_)
      part = part.transpose(-1, -2);
    projected.push_back(linear(
        normalize(part.flatten(2).contiguous(), band.norm), band.projection));
  }
  // The band-split module stores each projection into a float32 embedding
  // buffer.
  auto z = at::stack(projected, 1).to(at::kFloat);
  for (const auto &layer : layers_) {
    const auto seq =
        normalize(z, layer.name + ".norm").flatten(0, 1).contiguous();
    const auto zero = at::zeros(
        {layer.bidirectional ? 2 : 1, seq.size(0), layer.recurrent[1].size(1)},
        seq.options());
    const auto y =
        layer.gru
            ? std::get<0>(at::gru(seq, zero, layer.recurrent, true, 1, 0.0,
                                  false, layer.bidirectional, true))
            : std::get<0>(at::lstm(seq, {zero, zero}, layer.recurrent, true, 1,
                                   0.0, false, layer.bidirectional, true));
    const auto recurrent = y.reshape({z.size(0), z.size(1), z.size(2), -1});
    z = (linear(recurrent, layer.name + ".fc") + z).transpose(1, 2);
  }
  return z;
}

Tensor Bandit::mask(const Tensor &encoded, const Tensor &spectrum,
                    const std::string &stem) const {
  Tensor result;
  const auto root = root_ + "mask_estim." + stem + ".";
  for (size_t i = 0; i < bands_.size(); ++i) {
    const auto &band = bands_[i];
    const auto index = std::to_string(i);
    const auto name = root + "norm_mlp." + index;
    const auto normalized = normalize(encoded.select(1, i), name + ".norm");
    const auto hidden = linear(normalized, name + ".hidden.0").tanh();
    const auto values = at::glu(linear(hidden, name + ".output.0"), -1);
    auto m =
        at::view_as_complex(
            values.reshape({spectrum.size(0), spectrum.size(2), band.bins, 2})
                .contiguous())
            .transpose(1, 2);
    if (!result.defined())
      result = at::zeros(spectrum.sizes(), spectrum.options().dtype(
          v2_ ? at::kComplexFloat : m.scalar_type()));
    if (weighted_)
      m = m * weights_.at(root + "freq_weights/" + index).reshape({1, -1, 1});
    result.narrow(1, band.start, band.bins).add_(m);
  }
  return result;
}

Tensor Bandit::forward(const Tensor &audio) const {
  const auto spectrum = at::stft(audio.flatten(0, 1), fft_, hop_, win_, window_,
                                 true, pad_mode_, normalized_, true, true);
  const auto encoded = encode(spectrum);
  std::vector<Tensor> separated;
  for (const auto &stem : stems_) {
    const auto filtered = spectrum * mask(encoded, spectrum, stem);
    separated.push_back(at::istft(filtered, fft_, hop_, win_,
                                  weights_.at("istft.window"), true,
                                  normalized_, true, audio.size(-1), false)
                            .reshape_as(audio));
  }
  return at::stack(separated, 1);
}
} // namespace rvc::models
} // extern "C++"
