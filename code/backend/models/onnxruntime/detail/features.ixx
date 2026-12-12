module;
#include <torch/types.h>
#include <onnxruntime_c_api.h>

export module voc.models.onnxruntime.features;
import std;
import voc.inference.backends.onnxruntime;

export namespace voc::models::onnx_features {
torch::Tensor hubert(const onnxruntime::Session& session, const torch::Tensor& audio_16k, bool v1);
torch::Tensor rmvpe(const onnxruntime::Session& session, const torch::Tensor& mel);
torch::Tensor fcpe(const onnxruntime::Session& session, const torch::Tensor& audio);
torch::Tensor copy_float_output(const onnxruntime::Value& output, std::string_view name);
}

namespace voc::models::onnx_features {
torch::Tensor run(const onnxruntime::Session& session, const torch::Tensor& input,
                  const char* name, std::span<const char* const> outputs, std::size_t selected = 0);
}
