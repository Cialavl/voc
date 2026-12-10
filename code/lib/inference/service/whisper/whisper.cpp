module;
#include "lib/foundation/paths/fsutil.h"
#include "lib/inference/backends/ctranslate2/whisper_session.h"
#include "lib/inference/backends/ggml/whisper_session.h"
#include "lib/inference/models/whisper/ctranslate2/whisper_model.h"
#include "lib/inference/service/whisper/detail/ct2_gpu_client.h"
#include "lib/inference/service/whisper/detail/whisper_gpu_client.h"

module voc.inference.whisper;
import std;

namespace voc::vocsp {
namespace {

namespace ggml = whisper::ggml;
namespace ct2 = whisper::ct2;
namespace client = whisper::client;

#ifdef VOC_HAS_CT2_CPU
constexpr bool has_static_ct2 = true;
#else
constexpr bool has_static_ct2 = false;
#endif

} // namespace

struct WhisperSession::Impl {
    std::variant<ggml::Session, client::GpuWhisper, ct2::WhisperModel> backend;
};

WhisperSession::WhisperSession() : impl_(std::make_unique<Impl>()) {}
WhisperSession::~WhisperSession() = default;

std::unique_ptr<WhisperSession> WhisperSession::open(const WhisperRequest& request, std::string& error) {
    error.clear();
    try {
        auto session = std::unique_ptr<WhisperSession>(new WhisperSession);
        auto& backend = session->impl_->backend;
        const auto file = to_path(request.model_path);
        if (request.engine == WhisperEngine::CTranslate2) {
            ct2::validate_model_directory(file);
            if constexpr (has_static_ct2) {
                if (request.device != WhisperDevice::Cuda) {
                    backend.emplace<ct2::WhisperModel>(ct2::open_native(file, "cpu", request.precision));
                    return session;
                }
            }
            const char* device = "auto";
            if (request.device == WhisperDevice::Cpu) device = "cpu";
            if (request.device == WhisperDevice::Cuda) device = "cuda";
            backend.emplace<ct2::WhisperModel>(client::open_ct2(file, device, request.precision));
            return session;
        }

        std::string cuda_error;
        if (request.device != WhisperDevice::Cpu) {
            const bool available = request.require_extended
                ? client::gpu_whisper_extended_available() : client::gpu_whisper_available();
            if (available) {
                auto& cuda = backend.emplace<client::GpuWhisper>();
                if (cuda.create(request.model_path, cuda_error) && cuda.using_gpu()) return session;
            }
            if (request.device == WhisperDevice::Cuda) {
                if (cuda_error.empty()) cuda_error = client::gpu_whisper_status();
                error = "Whisper CUDA 不可用：" + cuda_error;
                return nullptr;
            }
        }
        auto local = ggml::open(file, false);
        if (!local) {
            error = "无法加载 whisper 模型：" + request.model_path;
            if (!cuda_error.empty()) error += "；GPU 模块错误：" + cuda_error;
            return nullptr;
        }
        backend.emplace<ggml::Session>(std::move(local));
        return session;
    } catch (const std::exception& failure) {
        error = failure.what();
        return nullptr;
    }
}

bool WhisperSession::transcribe(std::span<const float> mono_16k, const std::string& language, AsrResult& result,
                                std::string& error, const WhisperDecodeOptions& options) const {
    if (mono_16k.empty() || mono_16k.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        error = "待转写音频为空或超过长度上限";
        return false;
    }
    if (options.stop.stop_requested()) {
        error = "已取消";
        return false;
    }
    error.clear();
    result = {};
    result.seconds = static_cast<double>(mono_16k.size()) / whisper::sample_rate;
    try {
        if (const auto* ct2_model = std::get_if<ct2::WhisperModel>(&impl_->backend)) {
            result = ct2_model->transcribe(mono_16k, language, options);
            if (!options.stop.stop_requested()) return true;
            error = "已取消";
            return false;
        }
        if (const auto* cuda = std::get_if<client::GpuWhisper>(&impl_->backend)) {
            return cuda->transcribe(mono_16k, language, result, error, options);
        }
        return ggml::transcribe_cpu(std::get<ggml::Session>(impl_->backend), mono_16k, language, options, result, error);
    } catch (const std::exception& failure) {
        error = failure.what();
        return false;
    }
}

bool WhisperSession::using_gpu() const {
    if (const auto* model = std::get_if<ct2::WhisperModel>(&impl_->backend)) return model->using_cuda();
    return std::holds_alternative<client::GpuWhisper>(impl_->backend);
}

bool WhisperSession::is_multilingual() const {
    if (const auto* model = std::get_if<ct2::WhisperModel>(&impl_->backend)) return model->is_multilingual();
    return false;
}

std::string WhisperSession::backend_name() const {
    if (const auto* model = std::get_if<ct2::WhisperModel>(&impl_->backend)) return model->backend_name();
    return using_gpu() ? "GPU (Whisper CUDA)" : "CPU";
}

std::vector<std::string> whisper_languages() { return ggml::languages(); }
bool whisper_language_supported(std::string_view language) { return ggml::supports_language(language); }
bool whisper_backend_available() { return true; }
bool ct2_backend_available() { return has_static_ct2 || client::ct2_module_available(); }

} // namespace voc::vocsp
