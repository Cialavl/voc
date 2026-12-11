module;

#include <torch/torch.h>

module voc.inference.separation;
import voc.foundation.paths;
import std;
import rvc.pipeline;
import voc.inference.service.rvc;
import voc.inference.service.rvc.gpu_abi;
import voc.inference.service.detail.runtime_library;

namespace voc::inference {
namespace {

struct SeparationAbi {
    using Function = VocRvcGpuSeparateFn;
    static constexpr auto backend = VOC_INFERENCE_RVC;
    static constexpr auto variable = L"VOC_RVC_GPU_DLL";
    static constexpr auto file = L"voc_torch_gpu.dll";
    static constexpr auto name = "voc_rvc_gpu_separate";
};

struct StopHandler {
    VocRvcSeparationStopFn stop;
    void* context;
    void operator()() const noexcept { stop(context); }
};

struct SeparationCallbacks {
    const std::function<void(SeparationProgress)>& progress;
    std::stop_token stop;
    std::optional<std::stop_callback<StopHandler>> handler;
    std::exception_ptr error;
};

SeparationResult separate_cuda(const rvc::pipeline::SeparationRequest& request, int device_index,
    std::stop_token stop, const std::function<void(SeparationProgress)>& progress) {
    const auto run = gpu::entry<SeparationAbi>();
    if (!run) throw std::runtime_error("无法加载 voc_torch_gpu.dll 中的 PyMSS CUDA 分离入口");
    std::vector<const wchar_t*> inputs;
    for (const auto& input : request.inputs) inputs.push_back(input.c_str());
    const VocRvcSeparationOptions options{request.input.c_str(), request.primary.c_str(), request.secondary.c_str(),
        request.models.c_str(), request.weights.c_str(), request.config.c_str(), request.preset_id.c_str(),
        inputs.data(), inputs.size(), device_index, static_cast<int>(request.format), request.bitrate};
    SeparationCallbacks callbacks{progress, stop};
    VocRvcSeparationResult result{};
    char error[1024]{};
    const auto ok = run(&options, &result, &callbacks,
        [](void* user, std::size_t processed, std::size_t total, const char* message, int failed, float fraction) {
            auto& state = *static_cast<SeparationCallbacks*>(user);
            if (state.error) return 0;
            try {
                if (state.progress) state.progress({processed, total, message, failed != 0, fraction});
                return 1;
            } catch (...) {
                state.error = std::current_exception();
                return 0;
            }
        },
        [](void* user, VocRvcSeparationStopFn signal, void* token) {
            auto& state = *static_cast<SeparationCallbacks*>(user);
            if (signal) state.handler.emplace(state.stop, StopHandler{signal, token});
            else state.handler.reset();
        }, error, sizeof(error));
    if (callbacks.error) std::rethrow_exception(callbacks.error);
    if (!ok) throw std::runtime_error(error);
    return {result.total, result.completed, result.failed, result.cancelled != 0};
}

} // namespace

std::span<const SeparationPreset> separation_model_presets() {
    static const auto presets = [] {
        std::vector<SeparationPreset> result;
        for (const auto& preset : rvc::pipeline::separation_presets())
            result.push_back({preset.id, preset.model_type});
        return result;
    }();
    return presets;
}

SeparationResult separate(const SeparationRequest& request, std::stop_token stop,
    const std::function<void(SeparationProgress)>& progress) {
    rvc::pipeline::SeparationRequest native;
    native.input = to_path(request.input);
    native.primary = to_path(request.primary);
    native.secondary = to_path(request.secondary.empty() ? request.primary : request.secondary);
    native.models = to_path(request.models);
    native.weights = to_path(request.weights);
    native.config = to_path(request.config);
    native.preset_id = request.preset_id;
    for (const auto& path : request.inputs) native.inputs.push_back(to_path(path));
    switch (request.format) {
    case SeparationFormat::Wav: native.format = rvc::io::AudioFormat::Wav; break;
    case SeparationFormat::Flac: native.format = rvc::io::AudioFormat::Flac; break;
    case SeparationFormat::Mp3: native.format = rvc::io::AudioFormat::Mp3; break;
    case SeparationFormat::M4a: native.format = rvc::io::AudioFormat::M4a; break;
    }
    native.bitrate = request.bitrate;
    if (request.device == SeparationDevice::Cuda)
        return separate_cuda(native, request.device_index, stop, progress);
    if (request.device == SeparationDevice::DirectMl)
        native.device = "dml:" + std::to_string(request.device_index);
    const auto result = rvc::pipeline::separate_audio(native, stop, [&](rvc::pipeline::SeparationProgress event) {
        if (progress) progress({event.processed, event.total, std::move(event.message), event.error, event.file_fraction});
    });
    return {result.total, result.completed, result.failed, result.cancelled};
}

} // namespace voc::inference
