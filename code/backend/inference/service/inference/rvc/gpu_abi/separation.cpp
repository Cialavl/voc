module voc.inference.service.rvc.gpu_abi;
import std;
import rvc.io.format;
import rvc.pipeline.separation;
import rvc.runtime;

extern "C" __declspec(dllexport) int voc_rvc_gpu_separate(const VocRvcSeparationOptions* options,
    VocRvcSeparationResult* result, void* user, VocRvcSeparationProgressFn progress,
    VocRvcSeparationBindStopFn bind_stop, char* error, int error_size) {
    const auto fail = [&](const char* message) {
        if (error && error_size > 0) std::snprintf(error, error_size, "%s", message);
        return 0;
    };
    try {
        if (!options || !result || !options->input || !options->primary || !options->secondary ||
            !options->models || !options->weights || !options->config || !options->preset_id ||
            (options->input_count && !options->inputs))
            return fail("PyMSS 分离请求不完整");
        if (options->device_index < 0 ||
            !std::in_range<rvc::DeviceIndex>(options->device_index) ||
            options->format < 0 ||
            options->format > static_cast<int>(rvc::io::AudioFormat::M4a))
            return fail("PyMSS 设备编号或输出格式无效");
        rvc::pipeline::SeparationRequest request;
        request.input = options->input;
        request.primary = options->primary;
        request.secondary = options->secondary;
        request.models = options->models;
        request.weights = options->weights;
        request.config = options->config;
        request.preset_id = options->preset_id;
        for (std::size_t i = 0; i < options->input_count; ++i) {
            if (!options->inputs[i]) return fail("PyMSS 输入文件路径无效");
            request.inputs.emplace_back(options->inputs[i]);
        }
        request.device = std::format("cuda:{}", options->device_index);
        request.format = static_cast<rvc::io::AudioFormat>(options->format);
        request.bitrate = options->bitrate;

        std::stop_source stop;
        if (bind_stop) bind_stop(user, [](void* token) { static_cast<std::stop_source*>(token)->request_stop(); }, &stop);
        struct Unbind {
            VocRvcSeparationBindStopFn bind;
            void* user;
            ~Unbind() { if (bind) bind(user, nullptr, nullptr); }
        } unbind{bind_stop, user};
        const auto outcome = rvc::pipeline::separate_audio(request, stop.get_token(), [&](const auto& event) {
            if (progress && !progress(user, event.processed, event.total, event.message.c_str(),
                                      event.error, event.file_fraction)) stop.request_stop();
        });
        *result = {outcome.total, outcome.completed, outcome.failed, outcome.cancelled};
        return 1;
    } catch (const std::exception& ex) {
        return fail(ex.what());
    } catch (...) {
        return fail("PyMSS CUDA 分离失败");
    }
}
