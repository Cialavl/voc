module;
#include <torch/types.h>

module rvc.models.dml;
import std;
import voc.inference.backends.onnxruntime;
import rvc.models.dml.dml_assets;
#include "backend/models/onnxruntime/detail/features.h"

namespace voc::models::onnx_features {
using namespace rvc::models::dml;

torch::Tensor rmvpe(const onnxruntime::Session& session, const torch::Tensor& mel) {
    torch::Tensor input_mel = mel.to(torch::kCPU).contiguous().to(torch::kFloat32);
    if (!input_mel.defined() || input_mel.dim() != 3 || input_mel.size(0) != 1 ||
        input_mel.size(1) != 128) {
        throw std::runtime_error("ONNX RMVPE：mel 必须是 [1, 128, T] 的 CPU float32 张量");
    }
    const int64_t frames = input_mel.size(2);
    const int64_t aligned = ((frames + kRmvpeFrameAlign - 1) / kRmvpeFrameAlign) * kRmvpeFrameAlign;
    torch::Tensor padded = input_mel;
    if (aligned > frames) {
        // 官方 DML 分支：mel 帧数右补 0 到 32 的倍数再进网络（infer/rmvpe.py:541-562）。
        padded = torch::constant_pad_nd(input_mel, {0, aligned - frames}, 0.0);
    }
    const char* outputs[]{kRmvpeOutputName};
    auto salience = run(session, padded, kRmvpeInputName, outputs);
    return salience.slice(1, 0, frames).contiguous();
}

}  // namespace voc::models::onnx_features
