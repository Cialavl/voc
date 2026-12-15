export module voc.inference.service.enhancement.enhancement;
import std;
export import voc.inference.service.enhancement.denoise;

export extern "C++" {

namespace voc::inference {

// Preserve the engine's per-file progress and cancellation contract.
using gsv::train::UvrOptions;
// R10：request.device 可为 cpu/cuda/dml/auto；auto 由服务按权重模型族解析为具体设备
// （显式 dml 只对 FoxJoy ONNX 有效，CPU 专用候选不会先试 GPU）。execution 非空时回传
// 实际执行设备与自动回退原因，工作流据此写审计日志/阶段文案。
AudioBatchResult separate(const UvrOptions& request, std::stop_token stop,
                          const std::function<void(const gsv::train::AudioBatchProgress&)>& progress,
                          EnhancementExecution* execution = nullptr);

} // namespace voc::inference

}
