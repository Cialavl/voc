module;

module voc.inference.service.enhancement.enhancement;
import std;

extern "C++" {
namespace voc::inference {

AudioBatchResult separate(const UvrOptions& request, std::stop_token stop,
                          const std::function<void(const gsv::train::AudioBatchProgress&)>& progress,
                          EnhancementExecution* execution) {
    // 设备解析（纯规则）在本服务完成：模型只会收到 cpu/cuda/dml 这样的具体值。
    const auto plan = plan_enhancement_devices(enhancement_model_family(request.weights, true), request.device);
    if (!plan.error.empty()) throw std::invalid_argument(plan.error);
    return run_enhancement_with_devices(plan, execution, [&](std::string_view device) {
        UvrOptions options = request;
        options.device = std::string(device);
        return gsv::train::run_uvr(options, stop, progress);
    });
}

} // namespace voc::inference
} // extern "C++"
