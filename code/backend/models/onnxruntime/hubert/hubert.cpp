module;
#include <torch/types.h>

module rvc.models.dml;
import std;
import voc.inference.backends.onnxruntime;
import rvc.models.dml.dml_assets;
#include "backend/models/onnxruntime/detail/features.h"

namespace voc::models::onnx_features {
using namespace rvc::models::dml;

torch::Tensor hubert(const onnxruntime::Session& session, const torch::Tensor& audio_16k, bool v1) {
    torch::Tensor audio = audio_16k.to(torch::kCPU).contiguous().to(torch::kFloat32);
    if (!audio.defined() || audio.numel() <= 0) {
        throw std::runtime_error("ONNX HuBERT：输入音频为空");
    }
    const int64_t samples = audio.numel();
    if (samples < 400) {
        throw std::runtime_error(std::format(
            "ONNX HuBERT：输入太短（{} 采样），ContentVec 卷积前端至少需要 400 采样", samples));
    }
    torch::Tensor input = audio.reshape({1, samples});
    const char* outputs[]{kHubertV1OutputName, kHubertV2OutputName};
    return run(session, input, kHubertInputName, outputs, v1 ? 0 : 1);
}

}  // namespace voc::models::onnx_features
