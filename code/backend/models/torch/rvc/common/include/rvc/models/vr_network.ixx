module;
#include <torch/types.h>

export module rvc.models.vr_network;
import std;
export import rvc.io;

export extern "C++" {

namespace rvc::models {

// Shared convolution, recurrent layers and mask of the UVR 5.1 cascaded network.
class VrNetwork {
protected:
    using Tensor = torch::Tensor;
    using Convolution = Tensor (*)(const Tensor&, const Tensor&, const std::optional<Tensor>&,
                                   at::IntArrayRef, at::IntArrayRef, at::IntArrayRef, std::int64_t);
    Convolution conv_kernel_ = nullptr;
    Tensor convolution(const Tensor& x, const Tensor& kernel, const std::optional<Tensor>& bias = {},
                       at::IntArrayRef stride = {1,1}, at::IntArrayRef padding = {0,0},
                       at::IntArrayRef dilation = {1,1}, std::int64_t groups = 1) const {
        if (conv_kernel_) return conv_kernel_(x, kernel, bias, stride, padding, dilation, groups);
        return torch::conv2d(x, kernel, bias, stride, padding, dilation, groups);
    }
    std::unordered_map<std::string, Tensor> weights_;
    std::unordered_map<std::string, Tensor> fused_bias_;
    VrNetwork(const std::filesystem::path& path, torch::Device device) {
        const auto loaded = rvc::io::load_checkpoint_value(path);
        if (!loaded) throw std::runtime_error(loaded.error());
        if (!loaded->is_dict()) throw std::runtime_error("UVR VR 权重需要张量字典");
        for (const auto& [key, value] : loaded->as_dict()) {
            if (key.is_string() && value.is_tensor() && value.as_tensor().is_floating_point()) {
                weights_.emplace(key.as_string(), value.as_tensor().to(device, torch::kFloat32));
            }
        }
    }

    const Tensor& weight(const std::string& key) const {
        const auto found = weights_.find(key);
        if (found == weights_.end()) throw std::runtime_error("UVR VR 缺少张量 " + key);
        return found->second;
    }

    void configure_convolutions(bool fuse, bool channels_last) {
        const torch::NoGradGuard guard;
        if (fuse) {
            for (const auto& [name, mean] : weights_) {
                constexpr std::string_view suffix = ".running_mean";
                if (!name.ends_with(suffix)) continue;
                const auto bn = name.substr(0,name.size()-suffix.size());
                const auto dot = bn.rfind('.');
                if (dot == bn.npos || (bn.substr(dot+1) != "1" && bn.substr(dot+1) != "2")) continue;
                const auto conv = bn.substr(0,dot+1) + (bn.back() == '2' ? "1" : "0");
                const auto kernel = weights_.find(conv + ".weight");
                if (kernel == weights_.end() || kernel->second.dim() != 4) continue;
                const auto scale = weight(bn+".weight") * torch::rsqrt(weight(bn+".running_var") + 1e-5);
                kernel->second = kernel->second * scale.reshape({-1,1,1,1});
                fused_bias_[bn] = weight(bn+".bias") - mean * scale;
            }
        }
        if (channels_last) for (auto& [key, value] : weights_) {
            if (value.dim() == 4) value = value.contiguous(torch::MemoryFormat::ChannelsLast);
        }
    }

    Tensor batch_norm(const Tensor& input, const std::string& key) const {
        return torch::batch_norm(input, weight(key + ".weight"), weight(key + ".bias"),
                                 weight(key + ".running_mean"), weight(key + ".running_var"),
                                 false, 0.1, 1e-5, true);
    }

    Tensor conv_bn(const Tensor& x, const std::string& name, int stride, int padding,
                   bool leaky, int dilation = 1) const {
        const auto prefix = name + ".conv";
        Tensor y;
        const auto bn = prefix + (dilation > 1 ? ".2" : ".1");
        const auto bias = fused_bias_.find(bn);
        const std::optional<Tensor> fused = bias == fused_bias_.end() ? std::nullopt : std::optional<Tensor>{bias->second};
        if (dilation > 1) {
            y = convolution(x, weight(prefix + ".0.weight"), {}, {1, 1},
                              at::IntArrayRef{dilation, dilation}, {dilation, dilation}, x.size(1));
            y = convolution(y, weight(prefix + ".1.weight"), fused);
        } else {
            y = convolution(x, weight(prefix + ".0.weight"), fused, {stride, stride},
                              at::IntArrayRef{padding, padding});
        }
        if (!fused) y = batch_norm(y, bn);
        return leaky ? torch::leaky_relu(y, 0.01) : torch::relu(y);
    }

    Tensor dilated_conv(const Tensor& input, const std::string& key, int frequency, int time) const {
        const std::array<std::int64_t, 2> dilation{frequency, time};
        const auto bn = key + ".conv.1";
        const auto bias = fused_bias_.find(bn);
        if (bias != fused_bias_.end())
            return torch::relu(convolution(input, weight(key + ".conv.0.weight"), bias->second, {1,1}, dilation, dilation));
        const auto result = convolution(input, weight(key + ".conv.0.weight"), {}, {1,1}, dilation, dilation);
        return torch::relu(batch_norm(result, bn));
    }

    Tensor base_net(Tensor x, const std::string& prefix) const {
        std::array<Tensor, 5> skips;
        const int depth = weights_.contains(prefix + ".enc5.conv1.conv.0.weight") ? 5 : 4;
        for (int i = 1; i <= depth; ++i) {
            const auto enc = prefix + ".enc" + std::to_string(i);
            skips[i - 1] = conv_bn(x, enc + ".conv1", 1, 1, true);
            x = conv_bn(skips[i - 1], enc + ".conv2", 2, 1, true);
        }
        const auto aspp = prefix + ".aspp";
        const auto pooled = conv_bn(torch::adaptive_avg_pool2d(x, {1, x.size(3)}), aspp + ".conv1.1", 1, 0, false);
        const auto interpolated = torch::upsample_bilinear2d(pooled, {x.size(2), x.size(3)}, true);
        std::vector<Tensor> features{interpolated, conv_bn(x, aspp + ".conv2", 1, 0, false)};
        for (int branch = 3; branch <= 7; ++branch) {
            // Upstream registers the same module as conv6 and conv7. Loading a
            // checkpoint copies conv7 last, including its batch norm buffers.
            const bool shared = branch == 6 && weights_.contains(aspp + ".conv7.conv.0.weight");
            const auto key = aspp + ".conv" + std::to_string(shared ? 7 : branch);
            if (!weights_.contains(key + ".conv.0.weight")) break;
            const int dilation = branch == 3 ? 4 : branch == 4 ? 8 : 16;
            features.push_back(conv_bn(x, key, 1, dilation, false, dilation));
        }
        x = conv_bn(torch::cat(features, 1), aspp + ".bottleneck.0", 1, 0, false);
        for (int i = depth; i >= 1; --i) {
            x = torch::upsample_bilinear2d(x, {x.size(2) * 2, x.size(3) * 2}, true);
            const auto& skip = skips[i - 1];
            const auto start = (skip.size(3) - x.size(3)) / 2;
            x = conv_bn(torch::cat({x, skip.slice(3, start, start + x.size(3))}, 1),
                         prefix + ".dec" + std::to_string(i) + ".conv", 1, 1, false);
        }
        return x;
    }

    Tensor aspp_mask(const Tensor& mix, int bins) const {
        const auto x = mix.slice(2, 0, bins);
        const auto first = torch::cat({base_net(x.slice(2, 0, bins / 2), "stg1_low_band_net"),
                                      base_net(x.slice(2, bins / 2), "stg1_high_band_net")}, 2);
        const auto second = base_net(conv_bn(torch::cat({x, first}, 1), "stg2_bridge", 1, 0, false),
                                     "stg2_full_band_net");
        const auto third = base_net(conv_bn(torch::cat({x, first, second}, 1), "stg3_bridge", 1, 0, false),
                                    "stg3_full_band_net");
        const auto mask = torch::sigmoid(convolution(third, weight("out.weight")));
        return torch::cat({mask, mask.slice(2, bins - 1)}, 2);
    }

    Tensor deecho_lstm(const Tensor& input, const std::string& key) const {
        const auto flattened = conv_bn(input, key + ".conv", 1, 0, false).select(1, 0).permute({2, 0, 1});
        const auto lstm = key + ".lstm.";
        const std::array<Tensor, 8> parameters = {
            weight(lstm + "weight_ih_l0"), weight(lstm + "weight_hh_l0"),
            weight(lstm + "bias_ih_l0"), weight(lstm + "bias_hh_l0"),
            weight(lstm + "weight_ih_l0_reverse"), weight(lstm + "weight_hh_l0_reverse"),
            weight(lstm + "bias_ih_l0_reverse"), weight(lstm + "bias_hh_l0_reverse")};
        const auto zero = torch::zeros({2, flattened.size(1), parameters[1].size(1)}, flattened.options());
        const auto [sequence, hidden, cell] = torch::lstm(flattened, {zero, zero}, parameters, true, 1, 0, false, true, false);
        const auto dense = key + ".dense";
        const auto linear = torch::linear(sequence.flatten(0, 1), weight(dense + ".0.weight"), weight(dense + ".0.bias"));
        return torch::relu(batch_norm(linear, dense + ".1"))
            .reshape({input.size(3), input.size(0), 1, input.size(2)}).permute({1, 2, 3, 0});
    }

    Tensor deecho_net(const Tensor& input, const std::string& prefix) const {
        std::array<Tensor, 4> skips;
        auto x = conv_bn(input, prefix + ".enc1", 1, 1, false);
        for (int i = 2; i <= 5; ++i) {
            skips[i - 2] = x;
            const auto key = prefix + ".enc" + std::to_string(i);
            x = conv_bn(conv_bn(x, key + ".conv1", 2, 1, true), key + ".conv2", 1, 1, true);
        }
        const auto aspp = prefix + ".aspp";
        const auto pool = conv_bn(torch::adaptive_avg_pool2d(x, {1, x.size(3)}), aspp + ".conv1.1", 1, 0, false);
        const auto scaled = torch::upsample_bilinear2d(pool, {x.size(2), x.size(3)}, true);
        x = conv_bn(torch::cat({scaled, conv_bn(x, aspp + ".conv2", 1, 0, false),
                               dilated_conv(x, aspp + ".conv3", 4, 2),
                               dilated_conv(x, aspp + ".conv4", 8, 4),
                               dilated_conv(x, aspp + ".conv5", 12, 6)}, 1),
                    aspp + ".bottleneck", 1, 0, false);
        for (int i = 4; i >= 1; --i) {
            if (i == 1) x = torch::cat({x, deecho_lstm(x, prefix + ".lstm_dec2")}, 1);
            x = torch::upsample_bilinear2d(x, {x.size(2) * 2, x.size(3) * 2}, true);
            const auto& skip = skips[i - 1];
            const auto start = (skip.size(3) - x.size(3)) / 2;
            x = conv_bn(torch::cat({x, skip.slice(3, start, start + x.size(3))}, 1),
                         prefix + ".dec" + std::to_string(i) + ".conv1", 1, 1, false);
        }
        return x;
    }

    Tensor cascaded_mask(const Tensor& mix, int bins) const {
        const auto input = mix.slice(2, 0, bins);
        const auto low = input.slice(2, 0, bins / 2);
        const auto high = input.slice(2, bins / 2);
        const auto low1 = conv_bn(deecho_net(low, "stg1_low_band_net.0"), "stg1_low_band_net.1", 1, 0, false);
        const auto high1 = deecho_net(high, "stg1_high_band_net");
        const auto low2 = conv_bn(deecho_net(torch::cat({low, low1}, 1), "stg2_low_band_net.0"),
                                  "stg2_low_band_net.1", 1, 0, false);
        const auto high2 = deecho_net(torch::cat({high, high1}, 1), "stg2_high_band_net");
        const auto third = deecho_net(torch::cat({input, torch::cat({low1, high1}, 2), torch::cat({low2, high2}, 2)}, 1),
                                      "stg3_full_band_net");
        const auto mask = torch::sigmoid(convolution(third, weight("out.weight")));
        return torch::cat({mask, mask.slice(2, bins - 1)}, 2);
    }

};
} // namespace rvc::models

}
