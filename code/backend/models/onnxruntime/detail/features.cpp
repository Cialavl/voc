module;
#include <torch/types.h>

#include <cstring>

module rvc.models.dml;
import std;
import voc.inference.backends.onnxruntime;
#include "backend/models/onnxruntime/detail/features.h"

namespace voc::models::onnx_features {
torch::Tensor copy_float_output(const onnxruntime::Value& output, std::string_view what) {
    const auto info = output.info();
    if (info.type != voc::onnxruntime::ElementType::Float32) {
        throw std::runtime_error(std::format("ONNX Runtime：{} 输出不是 float32（type={}）", what,
                                             static_cast<int>(info.type)));
    }
    const auto shape = info.shape;
    const auto count = static_cast<int64_t>(info.elements);
    torch::Tensor tensor = torch::empty(shape, torch::TensorOptions().dtype(torch::kFloat32));
    if (count > 0) {
        std::memcpy(tensor.data_ptr<float>(), output.data(),
                    static_cast<size_t>(count) * sizeof(float));
    }
    return tensor;
}

torch::Tensor run(const onnxruntime::Session& session, const torch::Tensor& input,
                  const char* name, std::span<const char* const> outputs, std::size_t selected) {
    if (!input.defined() || !input.device().is_cpu() || input.scalar_type() != torch::kFloat32)
        throw std::invalid_argument(std::format("ONNX 输入 {} 需要 CPU float32 张量", name));
    auto data = input.contiguous();
    const auto shape = data.sizes();
    const onnxruntime::TensorInput view{data.data_ptr(), data.nbytes(), {shape.data(), shape.size()},
                                         voc::onnxruntime::ElementType::Float32};
    try {
        auto values = session.run(std::span(&name, 1), std::span(&view, 1), outputs);
        return copy_float_output(values.at(selected), outputs[selected]);
    } catch (const std::exception& error) {
        throw std::runtime_error(std::format("ONNX 特征提取 {} 失败：{}", name, error.what()));
    }
}

}  // namespace voc::models::onnx_features
