#include "lib/inference/service/rvc/gpu_abi/rvc_gpu_api.h"
#include "lib/inference/service/rvc/conversion_session.h"

#include <algorithm>
#include <cstring>
#include <string>

namespace {

std::string text_of(const char* value) {
    return value == nullptr ? std::string() : std::string(value);
}

void copy_text(char* dst, int size, const std::string& text) {
    if (dst == nullptr || size <= 0) return;
    const std::size_t n = std::min<std::size_t>(static_cast<std::size_t>(size - 1), text.size());
    std::memcpy(dst, text.data(), n);
    dst[n] = '\0';
}

} // namespace

extern "C" __declspec(dllexport) int voc_rvc_gpu_convert(const VocRvcGpuOptions* options, void* user,
    VocRvcGpuLogFn log_fn, VocRvcGpuProgressFn progress_fn, VocRvcGpuCancelFn cancel_fn,
    char* error, int error_size, char* out_path, int out_path_size,
    float* audio_seconds, double* elapsed_seconds) {
    if (options == nullptr) {
        copy_text(error, error_size, "RVC GPU 模块收到空参数");
        return 0;
    }
    voc::RvcOptions request;
    request.input_wav = text_of(options->input_wav);
    request.output_wav = text_of(options->output_wav);
    request.rvc_root = text_of(options->rvc_root);
    request.model_path = text_of(options->model_path);
    request.index_path = text_of(options->index_path);
    request.pitch = options->pitch;
    request.index_rate = options->index_rate;
    request.protect = options->protect;
    request.rms_mix = options->rms_mix;
    request.resample_sr = options->resample_sr;
    request.sid = options->sid;
    request.f0_method = text_of(options->f0_method);
    request.output_format = options->output_format;
    request.bitrate_kbps = options->bitrate_kbps;
    request.use_cuda = options->use_cuda != 0;
    request.automatic_device = options->automatic_device != 0;
    request.use_directml = options->use_directml != 0;
    request.device_index = options->device_index;
    request.fp16_mode = text_of(options->fp16_mode);

    voc::RvcConversionSession session;
    const auto outcome = session.run(std::move(request), {
        .log = [&](const std::string& text, int level) {
            if (log_fn) log_fn(user, text.c_str(), level);
        },
        .progress = [&](float fraction, const std::string& stage) {
            if (progress_fn) progress_fn(user, fraction, stage.c_str());
        },
        .cancelled = [&] { return cancel_fn && cancel_fn(user) != 0; },
    });
    if (audio_seconds) *audio_seconds = outcome.audio_seconds;
    if (elapsed_seconds) *elapsed_seconds = outcome.elapsed_seconds;
    copy_text(out_path, out_path_size, outcome.out_path);
    if (!outcome.ok) copy_text(error, error_size, outcome.cancelled ? "已取消" : outcome.error);
    return outcome.ok ? 1 : 0;
}
