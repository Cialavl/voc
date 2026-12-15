module voc.inference.service.enhancement.denoise;
import std;

extern "C++" {
namespace voc::inference {

AudioBatchResult denoise(const DenoiseOptions& request, std::stop_token stop,
                         const std::function<void(const gsv::train::AudioBatchProgress&)>& progress,
                         EnhancementExecution* execution) {
    // FRCRN 只支持 CPU/CUDA；自动模式先 CUDA，不可用时由计划回退 CPU，
    // 显式 CUDA 失败则原样抛错（不静默降级）。
    const auto plan = plan_enhancement_devices(enhancement_model_family(request.weights, false), request.device);
    if (!plan.error.empty()) throw std::invalid_argument(plan.error);
    return run_enhancement_with_devices(plan, execution, [&](std::string_view device) {
        DenoiseOptions options = request;
        options.device = std::string(device);
        return gsv::train::run_denoise(options, stop, progress);
    });
}

} // namespace voc::inference
} // extern "C++"
