module;
#include <torch/types.h>
#include <ATen/Functions.h>
#include <cmath>

module voc.models.demucs.htdemucs.htdemucs;
import std;

extern "C++" {
namespace rvc::models {
using torch::Tensor;

HTDemucs::HTDemucs(const Weights &weights, HTDemucsConfig config)
    : DemucsLayers(weights), config_(config) {
  while (
      weights.contains("encoder." + std::to_string(depth_) + ".conv.weight") ||
      weights.contains("encoder." + std::to_string(depth_) +
                       ".layers.0.conv.weight"))
    ++depth_;
  while (weights.contains("crosstransformer.layers." +
                          std::to_string(transformer_depth_) +
                          ".linear1.weight"))
    ++transformer_depth_;
  while (weights.contains("tencoder." + std::to_string(time_depth_) +
                          ".conv.weight"))
    ++time_depth_;
  if (!depth_ || (!transformer_depth_ && !config.legacy_hybrid) ||
      !time_depth_ || time_depth_ > depth_)
    throw std::invalid_argument("Incomplete HTDemucs encoder or transformer");
  // The source constructs its Hann coefficients on CPU before transferring them.
  window_ = at::hann_window(config.fft, torch::kFloat32)
                .to(weights.at("tencoder.0.conv.weight").device());
}

Tensor DemucsLayers::convolution(const Tensor &x, const std::string &name,
                                 int64_t stride, int64_t pad,
                                 bool transpose) const {
  const auto &w = weights_.at(name + ".weight");
  const auto &b = weights_.at(name + ".bias");
  if (w.dim() == 3)
    return transpose ? at::conv_transpose1d(x, w, b, stride, pad)
                     : at::conv1d(x, w, b, stride, pad);
  const int64_t pad_time = w.size(-1) / 2;
  return transpose ? at::conv_transpose2d(x, w, b, {stride, 1}, {pad, pad_time})
                   : at::conv2d(x, w, b, {stride, 1}, {pad, pad_time});
}

Tensor DemucsLayers::group(const Tensor &x, const std::string &name,
                           int64_t groups) const {
  if (!weights_.contains(name + ".weight"))
    return x;
  if (x.is_cuda())
    return at::group_norm(x, groups, weights_.at(name + ".weight"),
                          weights_.at(name + ".bias"), 1e-5);
  // Reduce each sample and channel group independently, including odd time
  // lengths.
  const auto rows = x.to(at::kFloat).reshape({x.size(0), groups, -1});
  const auto [variance, mean] = at::var_mean(rows, {-1}, false, true);
  const auto normalized =
      ((rows - mean) * at::rsqrt(variance + 1e-5)).reshape_as(x);
  std::vector<int64_t> affine(x.dim(), 1);
  affine[1] = x.size(1);
  return normalized * weights_.at(name + ".weight").reshape(affine) +
         weights_.at(name + ".bias").reshape(affine);
}

Tensor HTDemucs::norm(const Tensor &x, const std::string &name) const {
  if (!weights_.contains(name + ".weight"))
    return x;
  return at::layer_norm(x, {x.size(-1)}, weights_.at(name + ".weight"),
                        weights_.at(name + ".bias"));
}

Tensor DemucsLayers::recurrent(const Tensor &input,
                               const std::string &name) const {
  constexpr int64_t window = 200, stride = window / 2, trim = stride / 2;
  const auto batch = input.size(0), channels = input.size(1),
             length = input.size(2);
  auto x = input;
  if (length > window)
    x = x.unfold(2, window, stride)
            .permute({0, 2, 1, 3})
            .reshape({-1, channels, window});
  std::vector<Tensor> parameters;
  for (int i = 0; i < 2; ++i)
    for (const std::string direction : {"", "_reverse"})
      for (const std::string param :
           {"weight_ih", "weight_hh", "bias_ih", "bias_hh"})
        parameters.push_back(weights_.at(name + ".lstm." + param + "_l" +
                                         std::to_string(i) + direction));
  const auto zero = at::zeros({4, x.size(0), channels}, x.options());
  x = std::get<0>(at::lstm(x.permute({2, 0, 1}), {zero, zero}, parameters, true,
                           2, 0, false, true, false));
  x = at::linear(x, weights_.at(name + ".linear.weight"),
                 weights_.at(name + ".linear.bias"))
          .permute({1, 2, 0});
  if (length > window) {
    auto framed = x.reshape({batch, -1, channels, window});
    std::vector<Tensor> pieces;
    for (int64_t i = 0; i < framed.size(1); ++i) {
      auto frame = framed.select(1, i);
      pieces.push_back(frame.slice(
          -1, i == 0 ? 0 : trim,
          i == 0 || i + 1 < framed.size(1) ? window - trim : window));
    }
    x = at::cat(pieces, -1).slice(-1, 0, length);
  }
  return x + input;
}

Tensor DemucsLayers::local_attention(const Tensor &x,
                                     const std::string &name) const {
  constexpr int64_t heads = 4;
  const auto batch = x.size(0), channels = x.size(1), length = x.size(2);
  const auto project = [&](const std::string &key) {
    return convolution(x, name + "." + key, 1, 0)
        .reshape({batch, heads, -1, length});
  };
  auto dots =
      at::einsum("bhct,bhcs->bhts", {project("key"), project("query")}) /
      std::sqrt(channels / heads);
  if (weights_.contains(name + ".query_decay.weight")) {
    const auto decay = project("query_decay").sigmoid() / 2;
    const auto n = decay.size(2);
    const auto positions = at::arange(length, x.options());
    const auto delta = (positions.unsqueeze(1) - positions.unsqueeze(0)).abs();
    const auto kernel = -at::arange(1, n + 1, x.options()).reshape({-1, 1, 1}) *
                        delta / std::sqrt(n);
    dots += at::einsum("fts,bhfs->bhts", {kernel, decay});
  }
  dots.masked_fill_(at::eye(length, x.options().dtype(at::kBool)), -100);
  const auto result =
      at::einsum("bhts,bhct->bhcs", {dots.softmax(2), project("content")})
          .reshape_as(x);
  return x + convolution(result, name + ".proj", 1, 0);
}

Tensor DemucsLayers::dconv(Tensor x, const std::string &name) const {
  const bool frequency = x.dim() == 4;
  const auto shape = x.sizes().vec();
  if (frequency)
    x = x.transpose(1, 2).reshape({-1, shape[1], shape[3]});
  for (int i = 0;; ++i) {
    const auto layer = name + ".layers." + std::to_string(i);
    if (!weights_.contains(layer + ".0.weight"))
      break;
    const auto dilation = int64_t{1} << i;
    auto y = at::conv1d(x, weights_.at(layer + ".0.weight"),
                        weights_.at(layer + ".0.bias"), 1, dilation, dilation);
    y = at::gelu(group(y, layer + ".1", 1));
    int index = 3;
    const auto sub = [&](int k) { return layer + "." + std::to_string(k); };
    if (weights_.contains(sub(index) + ".lstm.weight_ih_l0"))
      y = recurrent(y, sub(index++));
    if (weights_.contains(sub(index) + ".query.weight"))
      y = local_attention(y, sub(index++));
    y = convolution(y, sub(index), 1, 0);
    x = x + at::glu(group(y, sub(index + 1), 1), 1) *
                weights_.at(sub(index + 3) + ".scale").unsqueeze(1);
  }
  return frequency ? x.reshape({shape[0], shape[2], shape[1], shape[3]})
                         .transpose(1, 2)
                   : x;
}

Tensor HTDemucs::encode(Tensor x, const std::string &name, const Tensor &inject,
                        bool band) const {
  if (weights_.contains(name + ".layers.0.conv.weight")) {
    const int64_t bins = x.size(2), stride = config_.stride;
    int64_t start = 0;
    std::vector<Tensor> parts;
    for (size_t i = 0; i <= config_.split_ratios.size(); ++i) {
      const auto layer = name + ".layers." + std::to_string(i);
      const auto kernel = weights_.at(layer + ".conv.weight").size(2);
      const auto pad = kernel / 4;
      const bool last = i == config_.split_ratios.size();
      int64_t end = bins;
      if (!last) {
        const auto limit = static_cast<int64_t>(
            std::nearbyint(bins * config_.split_ratios[i]));
        const auto length = limit - start + (start == 0 ? pad : 0);
        const auto frames = static_cast<int64_t>(
            std::nearbyint(double(length - kernel) / stride + 1));
        end = start + (frames - 1) * stride + kernel - (start == 0 ? pad : 0);
      }
      auto part = at::constant_pad_nd(
          x.slice(2, start, end), {0, 0, start == 0 ? pad : 0, last ? pad : 0});
      parts.push_back(encode(part, layer, {}, true));
      start = end - kernel + stride;
    }
    return at::cat(parts, 2);
  }
  const auto &weight = weights_.at(name + ".conv.weight");
  const bool time_only = weight.dim() == 3 && name.starts_with("encoder.");
  const auto stride = time_only ? config_.time_stride : config_.stride;
  if (time_only && x.dim() == 4)
    x = x.flatten(1, 2);
  if (x.dim() == 3 && x.size(-1) % stride)
    x = at::constant_pad_nd(x, {0, stride - x.size(-1) % stride});
  const auto pad = band || (config_.legacy_hybrid && x.dim() == 4 &&
                            x.size(2) <= weight.size(2))
                       ? 0
                       : weight.size(2) / 4;
  x = convolution(x, name + ".conv", stride, pad);
  if (config_.legacy_hybrid && name.starts_with("tencoder.") &&
      !weights_.contains(name + ".rewrite.weight"))
    return x;
  if (inject.defined())
    x = x + inject.unsqueeze(2);
  x = at::gelu(group(x, name + ".norm1", config_.norm_groups));
  x = dconv(x, name + ".dconv");
  if (weights_.contains(name + ".rewrite.weight")) {
    x = convolution(x, name + ".rewrite", 1,
                    weights_.at(name + ".rewrite.weight").size(2) / 2);
    x = at::glu(group(x, name + ".norm2", config_.norm_groups), 1);
  }
  return x;
}

Tensor HTDemucs::decode(Tensor x, const Tensor &skip, const std::string &name,
                        int64_t length, bool last, Tensor *pre,
                        bool band) const {
  if (weights_.contains(name + ".layers.0.conv_tr.weight")) {
    std::vector<Tensor> parts;
    const auto stride = config_.stride, bins = x.size(2);
    int64_t start = 0;
    for (size_t i = 0; i <= config_.split_ratios.size(); ++i) {
      const bool final = i == config_.split_ratios.size();
      const auto end = final ? bins
                             : static_cast<int64_t>(std::nearbyint(
                                   bins * config_.split_ratios[i]));
      const auto layer = name + ".layers." + std::to_string(i);
      auto part = decode(x.slice(2, start, end), skip.slice(2, start, end),
                         layer, length, true, nullptr, true);
      if (!parts.empty()) {
        const auto bias =
            weights_.at(layer + ".conv_tr.bias").reshape({1, -1, 1, 1});
        parts.back().slice(2, -stride).add_(part.narrow(2, 0, stride) - bias);
        part = part.slice(2, stride);
      }
      if (final)
        part = part.slice(2, 0, part.size(2) - stride / 2);
      if (!start)
        part = part.slice(2, stride / 2);
      parts.push_back(part);
      start = end;
    }
    const auto result = at::cat(parts, 2);
    return last ? result : at::gelu(result);
  }
  const auto &weight = weights_.at(name + ".conv_tr.weight");
  const auto stride =
      config_.legacy_hybrid && weight.dim() == 3 && name.starts_with("decoder.")
          ? config_.time_stride
          : config_.stride;
  if (weight.dim() == 4 && x.dim() == 3)
    x = x.reshape({x.size(0), weight.size(0), -1, x.size(2)});
  if (skip.defined())
    x = x + skip;
  if (weights_.contains(name + ".rewrite.weight")) {
    x = convolution(x, name + ".rewrite", 1,
                    weights_.at(name + ".rewrite.weight").size(2) / 2);
    x = at::glu(group(x, name + ".norm1", config_.norm_groups), 1);
  }
  x = dconv(x, name + ".dconv");
  if (pre)
    *pre = x;
  const auto pad =
      band || (config_.legacy_hybrid && x.dim() == 4 && x.size(2) == 1)
          ? 0
          : weight.size(2) / 4;
  x = group(convolution(x, name + ".conv_tr", stride, 0, true), name + ".norm2",
            config_.norm_groups);
  x = x.dim() == 4 ? x.narrow(2, pad, x.size(2) - 2 * pad)
                   : x.narrow(2, pad, length);
  return last ? x : at::gelu(x);
}

Tensor HTDemucs::transformer_layer(const Tensor &x, const Tensor &other,
                                   const std::string &name) const {
  const bool cross = other.defined();
  const auto attention = name + (cross ? ".cross_attn" : ".self_attn");
  const auto &w = weights_.at(attention + ".in_proj_weight");
  const auto &bias = weights_.at(attention + ".in_proj_bias");
  const auto q = norm(x, name + ".norm1").transpose(0,1);
  const auto kv = cross ? norm(other, name + ".norm2").transpose(0,1) : q;
  const auto heads = config_.heads, width = x.size(-1);
  const auto to_heads = [&](const Tensor &projected) {
    return projected.contiguous().view({projected.size(0), x.size(0), heads, width / heads})
        .permute({1,2,0,3});
  };
  std::vector<Tensor> qkv;
  if (cross) {
    const auto pair =
        at::linear(kv, w.slice(0, width), bias.slice(0, width)).chunk(2, -1);
    qkv = {at::linear(q, w.narrow(0, 0, width), bias.narrow(0, 0, width)),
           pair[0], pair[1]};
  } else
    qkv = at::linear(q, w, bias).chunk(3, -1);
  auto delta = at::scaled_dot_product_attention(
                   to_heads(qkv[0]), to_heads(qkv[1]), to_heads(qkv[2]))
                   .permute({2,0,1,3}).contiguous()
                   .view({x.size(0)*x.size(1),width});
  const auto linear = [&](const Tensor &input, const std::string &node) {
    return at::linear(input, weights_.at(node + ".weight"),
                      weights_.at(node + ".bias"));
  };
  delta = linear(delta, attention + ".out_proj").view({x.size(1),x.size(0),width}).transpose(0,1);
  if (weights_.contains(name + ".gamma_1.scale"))
    delta = delta * weights_.at(name + ".gamma_1.scale");
  const auto residual = x + delta;
  delta = linear(
      at::gelu(linear(norm(residual, name + (cross ? ".norm3" : ".norm2")),
                      name + ".linear1")),
      name + ".linear2");
  if (weights_.contains(name + ".gamma_2.scale"))
    delta = delta * weights_.at(name + ".gamma_2.scale");
  return group((residual + delta).transpose(1, 2), name + ".norm_out", 1)
      .transpose(1, 2);
}

void HTDemucs::transform(Tensor &x, Tensor &time) const {
  const auto b = x.size(0), f = x.size(2), t = x.size(3);
  const bool project = weights_.contains("channel_upsampler.weight");
  if (project) {
    x = convolution(x.flatten(2), "channel_upsampler", 1, 0)
            .reshape({b, -1, f, t});
    time = convolution(time, "channel_upsampler_t", 1, 0);
  }
  const auto c = x.size(1), half = c / 2;
  // The source makes the frequency/time grid on CPU and then transfers it to
  // the decoder.
  auto div = (at::arange(0, half, 2, torch::kFloat32) *
              (-std::log(config_.max_period) / half))
                 .exp();
  const auto grid = [&](int64_t length) {
    auto phase = at::arange(length, torch::kFloat32).unsqueeze(1) * div;
    return at::stack({phase.sin(), phase.cos()}, -1).flatten(1);
  };
  auto position = at::cat({grid(t).unsqueeze(1).expand({t, f, half}),
                           grid(f).unsqueeze(0).expand({t, f, half})},
                          2);
  x = norm(x.permute({0, 3, 2, 1}).reshape({b, t * f, c}),
           "crosstransformer.norm_in") +
      position.reshape({1, t * f, c}).to(x.device()) * config_.position_scale;
  const auto positions = time.options().dtype(at::kFloat);
  auto phase =
      at::arange(time.size(2), positions).unsqueeze(1) /
      at::pow(config_.max_period, at::arange(half, positions) / (half - 1));
  time = norm(time.transpose(1, 2), "crosstransformer.norm_in_t") +
         at::cat({phase.cos(), phase.sin()}, 1).unsqueeze(0) *
             config_.position_scale;
  for (int64_t i = 0; i < transformer_depth_; ++i) {
    const auto layer = "crosstransformer.layers." + std::to_string(i);
    const auto layer_time = "crosstransformer.layers_t." + std::to_string(i);
    const bool cross = weights_.contains(layer + ".cross_attn.in_proj_weight");
    auto previous = x;
    x = transformer_layer(x, cross ? time : Tensor{}, layer);
    time = transformer_layer(time, cross ? previous : Tensor{}, layer_time);
  }
  x = x.reshape({b, t, f, c}).permute({0, 3, 2, 1});
  time = time.transpose(1, 2);
  if (project) {
    x = convolution(x.flatten(2), "channel_downsampler", 1, 0)
            .reshape({b, -1, f, t});
    time = convolution(time, "channel_downsampler_t", 1, 0);
  }
}

void HTDemucs::hybrid_layers(Tensor &x, Tensor &time) const {
  std::vector<Tensor> spectral_skips, wave_skips;
  std::vector<int64_t> spectral_lengths, wave_lengths;
  for (int64_t i = 0; i < depth_; ++i) {
    const auto suffix = std::to_string(i);
    spectral_lengths.push_back(x.size(-1));
    Tensor inject;
    if (i < time_depth_) {
      wave_lengths.push_back(time.size(-1));
      time = encode(time, "tencoder." + suffix);
      if (i + 1 == time_depth_)
        inject = time;
      else
        wave_skips.push_back(time);
    }
    x = encode(x, "encoder." + suffix, inject);
    if (!i && weights_.contains("freq_emb.embedding.weight"))
      x = x + weights_.at("freq_emb.embedding.weight").t().unsqueeze(-1) *
                  config_.embedding_scale * config_.freq_embedding;
    spectral_skips.push_back(x);
  }
  x = at::zeros_like(x);
  const auto offset = depth_ - time_depth_;
  for (int64_t i = 0; i < depth_; ++i) {
    const auto index = depth_ - 1 - i;
    Tensor pre;
    x = decode(x, spectral_skips[index], "decoder." + std::to_string(i),
               spectral_lengths[index], index == 0, &pre);
    if (i >= offset) {
      const auto name = "tdecoder." + std::to_string(i - offset);
      time = i == offset ? decode(pre.squeeze(2), {}, name, wave_lengths[index],
                                  index == 0)
                         : decode(time, wave_skips[index], name,
                                  wave_lengths[index], index == 0);
    }
  }
}

Tensor HTDemucs::forward(const Tensor &wave) const {
  const auto b = wave.size(0), channels = wave.size(1), length = wave.size(2),
             fft = config_.fft, hop = fft / 4;
  const auto frames = (length + hop - 1) / hop, left = 3 * (hop / 2),
             right = left + frames * hop - length;
  auto flat = wave.flatten(0, 1);
  const auto extra = std::max<int64_t>(0, std::max(left, right) - length + 1);
  const auto extra_right = std::min(right, extra),
             extra_left = extra - extra_right;
  if (config_.legacy_padding)
    flat = at::constant_pad_nd(flat, {left, right});
  else {
    if (extra)
      flat = at::constant_pad_nd(flat, {extra_left, extra_right});
    flat = at::reflection_pad1d(flat, {left - extra_left, right - extra_right});
  }
  auto spec =
      at::stft(flat, fft, hop, fft, window_, true, "reflect", true, true, true)
          .narrow(1, 0, fft / 2)
          .narrow(2, 2, frames);
  auto x = at::view_as_real(spec)
               .reshape({b, channels, fft / 2, frames, 2})
               .permute({0, 1, 4, 2, 3})
               .reshape({b, channels * 2 * config_.subbands,
                         fft / 2 / config_.subbands, frames});
  const auto mean = x.mean({1, 2, 3}, true), std = x.std({1, 2, 3}, true, true);
  const auto mean_t = wave.mean({1, 2}, true),
             std_t = wave.std({1, 2}, true, true);
  x = (x - mean) / (std + 1e-5);
  auto time = (wave - mean_t) / (std_t + 1e-5);
  if (config_.legacy_hybrid)
    hybrid_layers(x, time);
  else {
    std::vector<Tensor> freq_skips, time_skips;
    std::vector<int64_t> lengths;
    for (int64_t i = 0; i < depth_; ++i) {
      lengths.push_back(time.size(-1));
      time = encode(time, "tencoder." + std::to_string(i));
      x = encode(x, "encoder." + std::to_string(i));
      if (i == 0 && weights_.contains("freq_emb.embedding.weight"))
        x = x + (weights_.at("freq_emb.embedding.weight").t().unsqueeze(-1) *
                 config_.embedding_scale) *
                    config_.freq_embedding;
      freq_skips.push_back(x);
      time_skips.push_back(time);
    }
    transform(x, time);
    for (int64_t i = 0; i < depth_; ++i) {
      const auto j = depth_ - 1 - i;
      x = decode(x, freq_skips[j], "decoder." + std::to_string(i), frames,
                 j == 0);
      time = decode(time, time_skips[j], "tdecoder." + std::to_string(i),
                    lengths[j], j == 0);
    }
  }
  const auto s = config_.sources;
  x = x.reshape({b, s, channels * 2, fft / 2, frames}) * std.unsqueeze(1) +
      mean.unsqueeze(1);
  auto spectrum =
      at::view_as_complex(x.reshape({b, s, channels, 2, fft / 2, frames})
                              .permute({0, 1, 2, 4, 5, 3})
                              .contiguous());
  spectrum = at::constant_pad_nd(spectrum.flatten(0, 2), {2, 2, 0, 1});
  const auto reconstructed =
      at::istft(spectrum, fft, hop, fft, window_, true, true, true,
                frames * hop + (config_.legacy_padding ? 0 : 2 * left))
          .narrow(-1, config_.legacy_padding ? 0 : left, length);
  time = time.reshape({b, s, channels, length}) * std_t.unsqueeze(1) +
         mean_t.unsqueeze(1);
  return time + reconstructed.reshape({b, s, channels, length});
}
} // namespace rvc::models
} // extern "C++"
