module;
#include <torch/types.h>

#include <ATen/Functions.h>
#include <cmath>

module voc.models.roformer.bs_roformer.hyperace;
import std;

extern "C++" {
namespace rvc::models {
namespace {
using at::Tensor;
using Weights = std::unordered_map<std::string, Tensor>;

Tensor resize(const Tensor &input, const Tensor &target) {
  return at::upsample_bilinear2d(input, {target.size(2), target.size(3)},
                                 false);
}

class Segmentation {
public:
  Segmentation(const Weights &weights, const std::string &prefix)
      : weights_(weights), prefix_(prefix) {}

  Tensor forward(const Tensor &input, int64_t bins) const {
    auto x = depthwise(input, "backbone.stem", {2, 1});
    std::array<Tensor, 4> pyramid;
    for (size_t i = 0; i < pyramid.size(); ++i) {
      const auto stage = "backbone.p" + std::to_string(i + 2);
      x = depthwise(x, stage + ".0", {2, i < 2 ? 1 : 2});
      pyramid[i] = x = c3k2(x, stage + ".1");
    }

    const auto fused = hyperace(pyramid);
    Tensor decoded;
    for (int level = 5; level >= 2; --level) {
      const auto n = std::to_string(level);
      const auto &skip = pyramid[level - 2];
      auto level_features = conv(skip, "decoder.skip_p" + n);
      if (decoded.defined()) {
        level_features = c3k2(resize(decoded, skip),
                              "decoder.up_d" + std::to_string(level + 1)) +
                         level_features;
      }
      decoded =
          level_features + weight("decoder.fusion_d" + n + ".gamma") *
                               conv(resize(fused, skip), "decoder.h_to_d" + n);
    }
    x = c3k2(decoded, "decoder.final_d2");
    x = at::upsample_bilinear2d(x, {input.size(2), x.size(3)}, false);
    for (int i = 1; i <= 4; ++i) {
      const auto stage = "upsample_head.block" + std::to_string(i);
      x = depthwise(x, stage + ".conv");
      const auto b = x.size(0), c = x.size(1) / 2, h = x.size(2), w = x.size(3);
      x = x.reshape({b, c, 2, h, w})
              .permute({0, 1, 3, 4, 2})
              .contiguous()
              .view({b, c, h, 2 * w});
      for (int j = 0; j < 2; ++j)
        x = tfc_tdf(x, stage + ".out_conv.blocks." + std::to_string(j));
    }
    if (x.size(3) != bins)
      x = at::upsample_bilinear2d(x, {x.size(2), bins}, false);
    return convolution(x, "upsample_head.final_conv");
  }

private:
  const Weights &weights_;
  const std::string &prefix_;

  const Tensor &weight(const std::string &name) const {
    return weights_.at(prefix_ + name);
  }

  Tensor convolution(const Tensor &x, const std::string &name,
                     at::IntArrayRef stride = {1, 1},
                     int64_t groups = 1) const {
    const auto &kernel = weight(name + ".weight");
    return at::conv2d(x, kernel, {}, stride,
                      {kernel.size(2) / 2, kernel.size(3) / 2}, {1, 1}, groups);
  }

  Tensor norm(const Tensor &x, const std::string &name) const {
    return at::instance_norm(x, weight(name + ".weight"),
                             weight(name + ".bias"), {}, {}, true, .1, 1e-8,
                             true);
  }

  Tensor linear(const Tensor &x, const std::string &name) const {
    return at::linear(x, weight(name + ".weight"));
  }

  Tensor conv(const Tensor &x, const std::string &name) const {
    return at::silu(norm(convolution(x, name + ".conv"), name + ".bn"));
  }

  Tensor depthwise(const Tensor &input, const std::string &name,
                   at::IntArrayRef stride = {1, 1}) const {
    const auto x = convolution(input, name + ".dwconv", stride, input.size(1));
    return at::silu(norm(convolution(x, name + ".pwconv"), name + ".bn"));
  }

  Tensor c3k(const Tensor &input, const std::string &name) const {
    auto x = conv(input, name + ".cv1");
    for (int i = 0;; ++i) {
      const auto block = name + ".m." + std::to_string(i);
      if (!weights_.contains(prefix_ + block + ".dsconv1.dwconv.weight"))
        break;
      x = x + depthwise(depthwise(x, block + ".dsconv1"), block + ".dsconv2");
    }
    return conv(at::cat({x, conv(input, name + ".cv2")}, 1), name + ".cv3");
  }

  Tensor c3k2(const Tensor &x, const std::string &name) const {
    return conv(c3k(conv(x, name + ".cv1"), name + ".m"), name + ".cv2");
  }

  Tensor adaptive_graph(const Tensor &image, const std::string &name) const {
    auto x = image.flatten(2).transpose(1, 2);
    const auto b = x.size(0), n = x.size(1), c = x.size(2);
    const auto gen = name + ".adaptive_hyperedge_gen";
    const auto &base = weight(gen + ".global_proto");
    const auto edges = base.size(0);
    constexpr int heads = 8;
    const auto pooled = x.transpose(1, 2);
    const auto mean = at::adaptive_avg_pool1d(pooled, {1}).squeeze(-1);
    const auto peak =
        std::get<0>(at::adaptive_max_pool1d(pooled, {1})).squeeze(-1);
    auto proto = base.unsqueeze(0) +
                 linear(at::cat({mean, peak}, 1), gen + ".context_mapper")
                     .view({b, edges, c});
    proto = proto.view({b, edges, heads, c / heads}).permute({0, 2, 3, 1});
    const auto q = linear(x, gen + ".query_proj")
                       .view({b, n, heads, c / heads})
                       .permute({0, 2, 1, 3});
    const auto a =
        (at::matmul(q, proto) * std::pow(static_cast<double>(c / heads), -.5))
            .mean(1)
            .transpose(1, 2)
            .softmax(-1);
    const auto edge_features =
        at::silu(linear(at::bmm(a, x), name + ".hypergraph_conv.W_e"));
    x = x + at::silu(linear(at::bmm(a.transpose(1, 2), edge_features),
                            name + ".hypergraph_conv.W_v"));
    return x.transpose(1, 2).reshape_as(image);
  }

  Tensor hyperace(const std::array<Tensor, 4> &p) const {
    const auto x = conv(at::cat({resize(p[0], p[2]), resize(p[1], p[2]), p[2],
                                 resize(p[3], p[2])},
                                1),
                        "hyperace.fuse_conv");
    const auto c = x.size(1);
    const auto branches =
        x.split_with_sizes({c / 2, c / 4, c - c / 2 - c / 4}, 1);
    std::vector<Tensor> high;
    for (int i = 0; i < 2; ++i) {
      const auto prefix = "hyperace.high_order_branch." + std::to_string(i);
      const auto graph =
          adaptive_graph(conv(branches[0], prefix + ".cv2"), prefix + ".ahc");
      high.push_back(
          conv(at::cat({graph, conv(branches[0], prefix + ".cv1")}, 1),
               prefix + ".cv3"));
    }
    return conv(
        at::cat({conv(at::cat(high, 1), "hyperace.high_order_fuse"),
                 c3k(branches[1], "hyperace.low_order_branch.0"), branches[2]},
                1),
        "hyperace.final_fuse");
  }

  Tensor tfc_tdf(const Tensor &input, const std::string &name) const {
    const auto x =
        convolution(at::silu(norm(input, name + ".tfc1.0")), name + ".tfc1.2");
    auto tdf = linear(at::silu(norm(x, name + ".tdf.0")), name + ".tdf.2");
    tdf = linear(at::silu(norm(tdf, name + ".tdf.3")), name + ".tdf.5");
    return convolution(at::silu(norm(x + tdf, name + ".tfc2.0")),
                       name + ".tfc2.2") +
           convolution(input, name + ".shortcut");
  }
};
} // namespace

torch::Tensor hyperace_mask(const Weights &weights, const std::string &prefix,
                            const Tensor &features, int64_t bins) {
  const auto mask = Segmentation(weights, prefix)
                        .forward(features.permute({0, 3, 1, 2}), bins);
  return mask.permute({0, 2, 3, 1}).reshape({mask.size(0), mask.size(2), -1});
}
} // namespace rvc::models
} // extern "C++"
