module;
#include <torch/torch.h>
#include <onnxruntime_c_api.h>

module voc.models.onnxruntime.features;
import std;
import voc.inference.backends.onnxruntime;

namespace voc::models::onnx_features {

torch::Tensor fcpe(const onnxruntime::Session& session, const torch::Tensor& audio) {
    const char* outputs[]{"f0_hz"};
    auto pitch = run(session, audio.reshape({1, -1, 1}), "audio", outputs);
    return torch::where(torch::isfinite(pitch) & pitch.gt(0), pitch, torch::zeros_like(pitch));
}

}  // namespace voc::models::onnx_features
