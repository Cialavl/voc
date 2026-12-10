#include "lib/inference/models/rmvpe/detail/rmvpe/e2e_model.hpp"

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rvc::models::detail {
namespace {

// 与 infer/rmvpe.py 中 E2E(4, 1, (2, 2)) 的结构参数一一对应。
constexpr double kBatchNormMomentum = 0.01;
constexpr double kBatchNormEps = 1e-5;
constexpr int64_t kEncoderLayers = 5;       // en_de_layers
constexpr int64_t kIntermediateLayers = 4;  // inter_layers
constexpr int64_t kDecoderLayers = 5;       // en_de_layers
constexpr int64_t kBlocksPerLayer = 4;      // n_blocks
constexpr int64_t kInChannels = 1;          // in_channels
constexpr int64_t kEnOutChannels = 16;      // en_out_channels
constexpr int64_t kMelBins = 128;
constexpr int64_t kGruInput = 3 * kMelBins;  // 384
constexpr int64_t kGruHidden = 256;
constexpr int64_t kGruDirections = 2;  // bidirectional
constexpr int64_t kGruLayers = 1;      // n_gru
constexpr int64_t kNCents = 360;

std::string shape_text(const std::array<int64_t, 4>& shape) {
    std::string text = "(";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i != 0) {
            text += ", ";
        }
        text += std::to_string(shape[i]);
    }
    text += ")";
    return text;
}

std::string shape_text(const torch::Tensor& tensor) {
    std::string text = "(";
    const auto sizes = tensor.sizes();
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (i != 0) {
            text += ", ";
        }
        text += std::to_string(sizes[i]);
    }
    text += ")";
    return text;
}

std::string qualify(const std::string& prefix, std::string_view suffix) {
    return prefix + std::string{suffix};
}

/// 把 source 里的张量指针追加到 target（设备迁移/校验用）。
void append_tensors(std::vector<torch::Tensor*>& target, const std::vector<torch::Tensor*>& source) {
    target.insert(target.end(), source.begin(), source.end());
}

/// CUDA + cuDNN 下把 GRU 的 8 个扁平权重打包进「同一块 storage」（等价 Python
/// nn.RNN.flatten_parameters()）：
///
/// cuDNN RNN 前向在 at::native::try_get_weight_buf 里用 weight_ih 的整块 storage 当
/// weight_buf，并要求它 >= 全部权重元素总数且各权重 data_ptr 与 cuDNN 期望布局一致；
/// 逐张量搬到 GPU 后每个权重是独立 storage（.contiguous() 也改变不了这一点），
/// 条件不满足就会在每次前向重新 compact 并打印
/// "RNN module weights are not part of single contiguous chunk of memory" 警告。
/// aten::_cudnn_rnn_flatten_weight 会新建一整块 buffer 并按 cuDNN 布局重排，
/// 同时把原权重 set_ 成这块 buffer 上的 view（参数值/形状不变）。
void flatten_gru_weights(std::vector<torch::Tensor>& gru_params) {
    if (gru_params.empty() || !gru_params.front().is_cuda()) {
        return;  // CPU 路径不需要（cuDNN 才检查）
    }
    if (!torch::_use_cudnn_rnn_flatten_weight()) {
        return;  // 当前 ATen 未编译 cuDNN 支持
    }
    // 与 torch::nn::GRU::flatten_parameters() 完全一致的参数：
    //   weight_stride0 = 4（GRU 每个方向的 [weight_ih, weight_hh, bias_ih, bias_hh]）
    //   mode = CUDNN_GRU(3)、hidden_size=256、proj_size=0、num_layers=1、
    //   batch_first=true、bidirectional=true（与 E2E 里的 BiGRU 一致）。
    constexpr int64_t kGruWeightStride0 = 4;
    constexpr int64_t kCudnnGruMode = 3;
    const torch::Device device = gru_params.front().device();
    torch::NoGradGuard no_grad;
    const c10::DeviceGuard device_guard(device);
    torch::_cudnn_rnn_flatten_weight(gru_params, kGruWeightStride0, kGruInput, kCudnnGruMode, kGruHidden,
                                     /*fn_proj_size=*/0, kGruLayers, /*fn_batch_first=*/true,
                                     /*fn_bidirectional=*/true);
}

/// rmvpe.pt 的 state_dict 访问器：按名字取张量，统一转成 CPU float32 连续张量。
///
/// 检查点里的权重是 float16；Python 侧 load_state_dict 到 float32 模型等价于
/// 逐元素 float16 → float32（精确），这里保持一致。
class Weights {
 public:
    explicit Weights(const std::unordered_map<std::string, torch::Tensor>& state) : state_(state) {}

    torch::Tensor tensor(std::string_view name) const {
        const auto it = state_.find(std::string{name});
        if (it == state_.end()) {
            throw std::runtime_error("rmvpe state_dict 缺少张量：" + std::string{name});
        }
        return it->second.to(torch::kFloat32).contiguous();
    }

    torch::Tensor tensor1d(std::string_view name, int64_t size) const {
        auto value = tensor(name);
        if (value.dim() != 1 || value.size(0) != size) {
            throw std::runtime_error("rmvpe 张量形状不符：" + std::string{name} + " 实际 " +
                                     shape_text(value) + "，期望 (" + std::to_string(size) + ")");
        }
        return value;
    }

    torch::Tensor tensor2d(std::string_view name, int64_t rows, int64_t cols) const {
        auto value = tensor(name);
        if (value.dim() != 2 || value.size(0) != rows || value.size(1) != cols) {
            throw std::runtime_error("rmvpe 张量形状不符：" + std::string{name} + " 实际 " +
                                     shape_text(value) + "，期望 (" + std::to_string(rows) + ", " +
                                     std::to_string(cols) + ")");
        }
        return value;
    }

    torch::Tensor tensor4d(std::string_view name, const std::array<int64_t, 4>& shape) const {
        auto value = tensor(name);
        if (value.dim() != 4 || value.size(0) != shape[0] || value.size(1) != shape[1] ||
            value.size(2) != shape[2] || value.size(3) != shape[3]) {
            throw std::runtime_error("rmvpe 张量形状不符：" + std::string{name} + " 实际 " +
                                     shape_text(value) + "，期望 " + shape_text(shape));
        }
        return value;
    }

 private:
    const std::unordered_map<std::string, torch::Tensor>& state_;
};

Conv2dWeights load_conv(const Weights& weights,
                        const std::string& prefix,
                        const std::array<int64_t, 4>& shape,
                        bool with_bias) {
    Conv2dWeights conv;
    conv.weight = weights.tensor4d(qualify(prefix, ".weight"), shape);
    if (with_bias) {
        conv.bias = weights.tensor1d(qualify(prefix, ".bias"), shape[0]);
    }
    return conv;
}

BatchNorm2dWeights load_batch_norm(const Weights& weights, const std::string& prefix, int64_t channels) {
    BatchNorm2dWeights bn;
    bn.weight = weights.tensor1d(qualify(prefix, ".weight"), channels);
    bn.bias = weights.tensor1d(qualify(prefix, ".bias"), channels);
    bn.running_mean = weights.tensor1d(qualify(prefix, ".running_mean"), channels);
    bn.running_var = weights.tensor1d(qualify(prefix, ".running_var"), channels);
    return bn;
}

/// ConvBlockRes（in、out 通道数不同时带 1x1 shortcut）。
ConvBlockResWeights load_conv_block(const Weights& weights,
                                    const std::string& prefix,
                                    int64_t in_channels,
                                    int64_t out_channels) {
    ConvBlockResWeights block;
    block.conv0 = load_conv(weights, qualify(prefix, ".conv.0"), {out_channels, in_channels, 3, 3}, false);
    block.bn0 = load_batch_norm(weights, qualify(prefix, ".conv.1"), out_channels);
    block.conv1 = load_conv(weights, qualify(prefix, ".conv.3"), {out_channels, out_channels, 3, 3}, false);
    block.bn1 = load_batch_norm(weights, qualify(prefix, ".conv.4"), out_channels);
    if (in_channels != out_channels) {
        block.shortcut = load_conv(weights, qualify(prefix, ".shortcut"), {out_channels, in_channels, 1, 1}, true);
    }
    return block;
}

/// ResEncoderBlock：第一块 in→out，其余 out→out；pool 由调用方按 kernel_size 决定。
ResEncoderBlockWeights load_encoder_block(const Weights& weights,
                                          const std::string& prefix,
                                          int64_t in_channels,
                                          int64_t out_channels,
                                          bool pool) {
    ResEncoderBlockWeights block;
    block.pool = pool;
    block.convs.reserve(static_cast<size_t>(kBlocksPerLayer));
    block.convs.push_back(load_conv_block(weights, qualify(prefix, ".conv.0"), in_channels, out_channels));
    for (int64_t j = 1; j < kBlocksPerLayer; ++j) {
        block.convs.push_back(
            load_conv_block(weights, qualify(prefix, ".conv." + std::to_string(j)), out_channels, out_channels));
    }
    return block;
}

/// ResDecoderBlock：ConvTranspose2d(in→out) + BN + ReLU，cat 后接 ConvBlockRes(out*2→out, out→out ...)。
ResDecoderBlockWeights load_decoder_block(const Weights& weights,
                                          const std::string& prefix,
                                          int64_t in_channels,
                                          int64_t out_channels) {
    ResDecoderBlockWeights block;
    block.up.weight = weights.tensor4d(qualify(prefix, ".conv1.0.weight"), {in_channels, out_channels, 3, 3});
    block.bn = load_batch_norm(weights, qualify(prefix, ".conv1.1"), out_channels);
    block.convs.reserve(static_cast<size_t>(kBlocksPerLayer));
    block.convs.push_back(load_conv_block(weights, qualify(prefix, ".conv2.0"), out_channels * 2, out_channels));
    for (int64_t j = 1; j < kBlocksPerLayer; ++j) {
        block.convs.push_back(
            load_conv_block(weights, qualify(prefix, ".conv2." + std::to_string(j)), out_channels, out_channels));
    }
    return block;
}

}  // namespace

torch::Tensor Conv2dWeights::forward(const torch::Tensor& input) const {
    // 注意：ArrayRef 不能绑定跨语句的 initializer_list 临时量（会悬垂），所以直接在实参位置构造。
    return torch::conv2d(input, weight, bias, at::IntArrayRef{1, 1}, at::IntArrayRef{1, 1});
}

torch::Tensor Conv2dWeights::forward_pointwise(const torch::Tensor& input) const {
    return torch::conv2d(input, weight, bias, at::IntArrayRef{1, 1}, at::IntArrayRef{0, 0});
}

torch::Tensor Conv2dWeights::forward_transposed(const torch::Tensor& input) const {
    return torch::conv_transpose2d(input, weight, bias, at::IntArrayRef{2, 2}, at::IntArrayRef{1, 1},
                                   at::IntArrayRef{1, 1});
}

torch::Tensor BatchNorm2dWeights::forward(const torch::Tensor& input) const {
    return torch::batch_norm(input, weight, bias, running_mean, running_var, /*training=*/false,
                             kBatchNormMomentum, kBatchNormEps, /*cudnn_enabled=*/false);
}

torch::Tensor ConvBlockResWeights::forward(const torch::Tensor& input) const {
    torch::Tensor y = conv0.forward(input);
    y = bn0.forward(y);
    y = torch::relu(y);
    y = conv1.forward(y);
    y = bn1.forward(y);
    y = torch::relu(y);
    const torch::Tensor residual = shortcut ? shortcut->forward_pointwise(input) : input;
    return y + residual;
}

std::pair<torch::Tensor, torch::Tensor> ResEncoderBlockWeights::forward(const torch::Tensor& input) const {
    torch::Tensor output = forward_convs(input);
    if (!pool) {
        return {output, torch::Tensor()};
    }
    return {output, torch::avg_pool2d(output, /*kernel_size=*/{2, 2})};
}

torch::Tensor ResEncoderBlockWeights::forward_convs(const torch::Tensor& input) const {
    torch::Tensor output = input;
    for (const auto& block : convs) {
        output = block.forward(output);
    }
    return output;
}

torch::Tensor ResDecoderBlockWeights::forward(const torch::Tensor& input, const torch::Tensor& concat) const {
    torch::Tensor y = up.forward_transposed(input);
    y = bn.forward(y);
    y = torch::relu(y);
    y = torch::cat({y, concat}, /*dim=*/1);
    for (const auto& block : convs) {
        y = block.forward(y);
    }
    return y;
}

std::vector<torch::Tensor*> Conv2dWeights::mutable_tensors() {
    std::vector<torch::Tensor*> tensors;
    tensors.reserve(2);
    tensors.push_back(&weight);
    if (bias) {
        tensors.push_back(&(*bias));
    }
    return tensors;
}

std::vector<torch::Tensor*> BatchNorm2dWeights::mutable_tensors() {
    std::vector<torch::Tensor*> tensors;
    tensors.reserve(4);
    tensors.push_back(&weight);
    tensors.push_back(&bias);
    tensors.push_back(&running_mean);
    tensors.push_back(&running_var);
    return tensors;
}

std::vector<torch::Tensor*> ConvBlockResWeights::mutable_tensors() {
    std::vector<torch::Tensor*> tensors;
    append_tensors(tensors, conv0.mutable_tensors());
    append_tensors(tensors, bn0.mutable_tensors());
    append_tensors(tensors, conv1.mutable_tensors());
    append_tensors(tensors, bn1.mutable_tensors());
    if (shortcut) {
        append_tensors(tensors, shortcut->mutable_tensors());
    }
    return tensors;
}

std::vector<torch::Tensor*> ResEncoderBlockWeights::mutable_tensors() {
    std::vector<torch::Tensor*> tensors;
    for (auto& block : convs) {
        append_tensors(tensors, block.mutable_tensors());
    }
    return tensors;
}

std::vector<torch::Tensor*> ResDecoderBlockWeights::mutable_tensors() {
    std::vector<torch::Tensor*> tensors;
    append_tensors(tensors, up.mutable_tensors());
    append_tensors(tensors, bn.mutable_tensors());
    for (auto& block : convs) {
        append_tensors(tensors, block.mutable_tensors());
    }
    return tensors;
}

std::expected<E2eModel, std::string> E2eModel::load(
    const std::unordered_map<std::string, torch::Tensor>& state_dict) {
    try {
        const Weights weights(state_dict);
        E2eModel model;

        model.encoder_bn_ = load_batch_norm(weights, "unet.encoder.bn", kInChannels);

        // Encoder：in_channels 从 1 开始，每层输出 *2；每层 ConvBlockRes×4 后 AvgPool2d(2, 2)。
        int64_t in_channels = kInChannels;
        int64_t out_channels = kEnOutChannels;
        for (int64_t layer = 0; layer < kEncoderLayers; ++layer) {
            model.encoder_layers_.push_back(load_encoder_block(
                weights, "unet.encoder.layers." + std::to_string(layer), in_channels, out_channels,
                /*pool=*/true));
            in_channels = out_channels;
            out_channels *= 2;
        }

        // Intermediate：无池化，首层 256 → 512，之后保持 512。
        int64_t inter_in = in_channels;
        const int64_t inter_out = out_channels;
        for (int64_t layer = 0; layer < kIntermediateLayers; ++layer) {
            model.intermediate_layers_.push_back(load_encoder_block(
                weights, "unet.intermediate.layers." + std::to_string(layer), inter_in, inter_out,
                /*pool=*/false));
            inter_in = inter_out;
        }

        // Decoder：每层通道减半。
        int64_t decoder_in = out_channels;
        for (int64_t layer = 0; layer < kDecoderLayers; ++layer) {
            const int64_t decoder_out = decoder_in / 2;
            model.decoder_layers_.push_back(load_decoder_block(
                weights, "unet.decoder.layers." + std::to_string(layer), decoder_in, decoder_out));
            decoder_in = decoder_out;
        }

        // cnn：Conv2d(16 → 3, 3x3, padding 1)，带 bias。
        model.cnn_ = load_conv(weights, "cnn", {3, kEnOutChannels, 3, 3}, /*with_bias=*/true);

        // BiGRU(384 → 256*2)：按 PyTorch nn.GRU 的扁平权重顺序取 8 个张量。
        model.gru_params_.reserve(static_cast<size_t>(4 * kGruLayers * kGruDirections));
        for (int64_t layer = 0; layer < kGruLayers; ++layer) {
            const std::string layer_suffix = "_l" + std::to_string(layer);
            for (int64_t direction = 0; direction < kGruDirections; ++direction) {
                const std::string suffix = layer_suffix + (direction == 0 ? "" : "_reverse");
                model.gru_params_.push_back(
                    weights.tensor2d("fc.0.gru.weight_ih" + suffix, 3 * kGruHidden, kGruInput));
                model.gru_params_.push_back(
                    weights.tensor2d("fc.0.gru.weight_hh" + suffix, 3 * kGruHidden, kGruHidden));
                model.gru_params_.push_back(weights.tensor1d("fc.0.gru.bias_ih" + suffix, 3 * kGruHidden));
                model.gru_params_.push_back(weights.tensor1d("fc.0.gru.bias_hh" + suffix, 3 * kGruHidden));
            }
        }

        model.fc_weight_ = weights.tensor2d("fc.1.weight", kNCents, 2 * kGruHidden);
        model.fc_bias_ = weights.tensor1d("fc.1.bias", kNCents);
        return model;
    } catch (const std::exception& error) {
        return std::unexpected(std::string{"RMVPE E2E 权重加载失败："} + error.what());
    }
}

std::vector<torch::Tensor*> E2eModel::mutable_tensors() {
    std::vector<torch::Tensor*> tensors;
    append_tensors(tensors, encoder_bn_.mutable_tensors());
    for (auto& layer : encoder_layers_) {
        append_tensors(tensors, layer.mutable_tensors());
    }
    for (auto& layer : intermediate_layers_) {
        append_tensors(tensors, layer.mutable_tensors());
    }
    for (auto& layer : decoder_layers_) {
        append_tensors(tensors, layer.mutable_tensors());
    }
    append_tensors(tensors, cnn_.mutable_tensors());
    for (auto& param : gru_params_) {
        tensors.push_back(&param);
    }
    tensors.push_back(&fc_weight_);
    tensors.push_back(&fc_bias_);
    return tensors;
}

void E2eModel::to(const torch::Device& device, torch::ScalarType dtype) {
    torch::NoGradGuard no_grad;
    const std::vector<torch::Tensor*> tensors = mutable_tensors();
    for (torch::Tensor* tensor : tensors) {
        *tensor = tensor->to(device, dtype);
        // 只比较设备类型：torch::kCUDA 这类不带 index 的请求会落到“当前 CUDA 设备”，
        // 具体 index 由上层 Rmvpe::Impl 解析后记录；dtype 必须精确一致。
        TORCH_CHECK(tensor->device().type() == device.type() && tensor->scalar_type() == dtype,
                    "RMVPE 权重迁移失败：期望 ", device, "/", dtype, "，实际 ",
                    tensor->device(), "/", tensor->scalar_type());
    }
    // GPU 上把 BiGRU 权重重新 compact 成单块连续 buffer，避免 cuDNN 每次前向重新打包。
    // （half 权重同样适用：flatten 会用 CUDNN_DATA_HALF 的 flat buffer。）
    flatten_gru_weights(gru_params_);
}

torch::Tensor E2eModel::forward(const torch::Tensor& mel) const {
    torch::NoGradGuard no_grad;

    // 权重/输入同设备同 dtype（fp32 或 fp16）。half 路径的卷积/BatchNorm/GRU 交给
    // ATen/cuDNN 实现：cuDNN RNN 与 batch_norm 对 half 输入内部用 float32 累加，
    // 精度敏感的小范围归约不需要在模块里再手工 upcast。
    // mel: [1, 128, T] → [1, 1, T, 128]（Python: mel.transpose(-1, -2).unsqueeze(1)）。
    torch::Tensor x = mel.transpose(1, 2).unsqueeze(1);

    x = encoder_bn_.forward(x);
    std::vector<torch::Tensor> concat_tensors;
    concat_tensors.reserve(encoder_layers_.size());
    for (const auto& layer : encoder_layers_) {
        auto [block_output, pooled] = layer.forward(x);
        concat_tensors.push_back(std::move(block_output));
        x = std::move(pooled);
    }

    for (const auto& layer : intermediate_layers_) {
        x = layer.forward_convs(x);
    }

    for (size_t i = 0; i < decoder_layers_.size(); ++i) {
        x = decoder_layers_[i].forward(x, concat_tensors[concat_tensors.size() - 1 - i]);
    }

    // [1, 16, T, 128] → [1, 3, T, 128] → [1, T, 3, 128] → flatten(-2) → [1, T, 384]
    x = cnn_.forward(x);
    x = x.transpose(1, 2).flatten(2);

    // BiGRU（batch_first=True）：hx 全零，输出 [1, T, 512]。
    const int64_t batch = x.size(0);
    const torch::Tensor hx = torch::zeros({kGruLayers * kGruDirections, batch, kGruHidden}, x.options());
    const torch::Tensor gru_output =
        std::get<0>(torch::gru(x, hx, gru_params_, /*has_biases=*/true, kGruLayers, /*dropout=*/0.0,
                              /*train=*/false, /*bidirectional=*/true, /*batch_first=*/true));

    return torch::sigmoid(torch::linear(gru_output, fc_weight_, fc_bias_));
}

}  // namespace rvc::models::detail
