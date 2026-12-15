#pragma once

// Private declaration header for the rvc.models.dml implementation units
// (ort_dml.cpp, hubert.cpp, rmvpe.cpp, fcpe.cpp, features.cpp).
//
// Include after the global module fragment's Torch include plus:
//   module rvc.models.dml;
//   import std;
//   import voc.inference.backends.onnxruntime;
// Declarations attach to the rvc.models.dml module and are not exported.

namespace voc::models::onnx_features {
torch::Tensor hubert(const onnxruntime::Session& session, const torch::Tensor& audio_16k, bool v1);
torch::Tensor rmvpe(const onnxruntime::Session& session, const torch::Tensor& mel);
torch::Tensor fcpe(const onnxruntime::Session& session, const torch::Tensor& audio);
torch::Tensor copy_float_output(const onnxruntime::Value& output, std::string_view name);

torch::Tensor run(const onnxruntime::Session& session, const torch::Tensor& input,
                  const char* name, std::span<const char* const> outputs, std::size_t selected = 0);
}  // namespace voc::models::onnx_features
