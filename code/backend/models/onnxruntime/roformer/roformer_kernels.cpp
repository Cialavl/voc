module;
#include <torch/types.h>
#include <torch/torch.h>
#include "net_graph.pb.h"

#include <cctype>
#include <cstdlib>

module rvc.models.dml.native_graph;
import std;
import rvc.models.dml;

extern "C++" {
namespace rvc::models {
namespace {
using dml::NetGraph;
using torch::Tensor;

std::string cast(NetGraph& graph, const std::string& input, int type) {
    auto& node = graph.add("Cast", input + "_cast", {input});
    auto* attr = node.add_attribute();
    attr->set_name("to");
    attr->set_type(2);
    attr->set_i(type);
    return node.output(0);
}

std::string projection_graph(bool half) {
    NetGraph graph("pymss_projection");
    const int dtype = half ? 10 : 1;
    graph.shaped_input("input", dtype, {-1, -1, -1});
    graph.shaped_input("weight", dtype, {-1, -1});
    graph.shaped_input("bias", dtype, {-1});
    auto input = half ? cast(graph, "input", 1) : "input";
    auto weight = half ? cast(graph, "weight", 1) : "weight";
    // Accumulate in float, round the product before adding the model bias.
    auto product = graph.op("MatMul", {input, graph.transpose(weight, {1, 0})});
    if (half) product = cast(graph, product, 10);
    auto result = graph.op("Add", {product, "bias"});
    return graph.shaped_output(result, {-1, -1, -1}, dtype);
}

std::string attention_graph(bool half) {
    NetGraph graph("pymss_attention");
    const int dtype = half ? 10 : 1;
    for (auto name : {"q", "k", "v"}) graph.shaped_input(name, dtype, {-1, -1, -1, -1});
    graph.shaped_input("scale", 1, {1});
    auto q = half ? cast(graph, "q", 1) : "q";
    auto k = half ? cast(graph, "k", 1) : "k";
    auto v = half ? cast(graph, "v", 1) : "v";
    auto logits = graph.op("MatMul", {q, graph.transpose(k, {0, 1, 3, 2})});
    if (half) logits = cast(graph, cast(graph, logits, 10), 1);
    auto scores = graph.axis_op("Softmax", {graph.op("Mul", {logits, "scale"})}, -1);
    if (half) scores = cast(graph, cast(graph, scores, 10), 1);
    auto result = graph.op("MatMul", {scores, v});
    if (half) result = cast(graph, result, 10);
    return graph.shaped_output(result, {-1, -1, -1, -1}, dtype);
}

std::string lower(std::string value) {
    std::ranges::transform(value, value.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return value;
}

std::mutex policy_mutex;
std::set<std::pair<int, bool>> fp32_models;

class DirectMLKernels final : public RoformerKernels {
public:
    explicit DirectMLKernels(int adapter) : adapter_(adapter) {
        dml::DmlOptions options;
        options.adapter_index = adapter;
        auto backend = dml::DmlBackend::load_compute(options);
        if (!backend) throw std::runtime_error(backend.error());
        runtime_ = std::move(*backend);
        if (runtime_->info().execution_provider != "dml") throw std::runtime_error("PyMSS DirectML 设备不可用");
    }
    void set_architecture(bool mel, std::optional<bool> use_half) override {
        mel_ = mel;
        if (use_half.has_value()) {
            half_ = *use_half;
            retry_ = false;
            return;
        }
        const char* env = std::getenv("PYMSS_DML_MODEL_DTYPE");
        auto policy = lower(env ? env : "auto");
        if (policy.starts_with("torch.")) policy.erase(0, 6);
        if (policy == "fp32" || policy == "float32" || policy == "float") half_ = false;
        else if (policy == "fp16" || policy == "float16" || policy == "half") half_ = true;
        else {
            std::lock_guard lock(policy_mutex);
            half_ = !fp32_models.contains({adapter_, mel_});
            retry_ = half_;
        }
    }
    Tensor linear(const Tensor& x, const Tensor& weight, const Tensor& bias) override {
        if (!projection_) {
            std::println(stderr, "[PyMSS] DirectML adapter={} {} chunk=88200 overlap=22050 batch=1",
                         adapter_, half_ ? "FP16" : "FP32");
            projection_ = runtime_->open_network(projection_graph(half_), "pymss_projection");
        }
        const auto dtype = half_ ? torch::kHalf : torch::kFloat;
        auto result = projection_({x.to(dtype), weight.to(dtype), bias.defined() ? bias.to(dtype) : torch::zeros({1}, dtype)});
        // DirectML drivers can saturate an FP16 multiply instead of returning infinity.
        // A saturated layer cannot safely be fed into subsequent normalization.
        if (half_ && !(result.abs().amax().item<float>() < 65504.f))
            throw std::runtime_error("PyMSS FP16 projection exceeded its finite range");
        return result;
    }
    Tensor attention(const Tensor& q, const Tensor& k, const Tensor& v, double scale) override {
        if (!attention_) attention_ = runtime_->open_network(attention_graph(half_), "pymss_attention");
        const auto dtype = half_ ? torch::kHalf : torch::kFloat;
        return attention_({q.to(dtype), k.to(dtype), v.to(dtype), torch::tensor({static_cast<float>(scale)})});
    }
    bool retry_float32(const std::exception& error) override {
        if (!retry_ || !half_ || dynamic_cast<const std::bad_alloc*>(&error)) return false;
        const auto message = lower(error.what());
        for (auto marker : {"out of memory", "e_outofmemory", "not enough memory", "failed to allocate", "allocation failed"})
            if (message.contains(marker)) return false;
        std::println(stderr, "[PyMSS] DirectML FP16 失败，重新用 FP32 处理音频：{}", error.what());
        projection_ = {};
        attention_ = {};
        half_ = false;
        retry_ = false;
        std::lock_guard lock(policy_mutex);
        fp32_models.emplace(adapter_, mel_);
        return true;
    }
private:
    int adapter_;
    bool half_ = true, retry_ = false, mel_ = false;
    std::shared_ptr<dml::DmlBackend> runtime_;
    dml::Network projection_, attention_;
};
}

torch::Device roformer_device(const std::string& name, RoformerOptions& options) {
    if (const auto adapter = dml::parse_adapter(name)) {
        options.kernels = std::make_shared<DirectMLKernels>(*adapter);
        return torch::kCPU;
    }
    options.kernels.reset();
    auto target = torch::Device(name);
    if (target.is_cuda() && !options.cuda_device_ids.empty()) {
        const auto first = options.cuda_device_ids.front();
        if (target.has_index() && target.index() != first)
            throw std::invalid_argument("CUDA device must match the first --device-id");
        target = torch::Device(torch::kCUDA, static_cast<c10::DeviceIndex>(first));
    }
    return target;
}
} // namespace rvc::models
} // extern "C++"
