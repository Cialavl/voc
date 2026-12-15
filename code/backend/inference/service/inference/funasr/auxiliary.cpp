module;
#include "../../runtime/gpu_abi/auxiliary_asr.h"
#include "auxiliary_state.h"

module voc.inference.service.asr_auxiliary;
import std;
import voc.inference.service.runtime;
import voc.foundation.paths;
import voc.models.ct_transformer.punctuation.asr_punctuation;
import voc.models.funasr.uniasr_yue.asr_uniasr;
import voc.models.silero_vad.vad;

extern "C++" {
namespace voc::inference {
namespace {
using auxiliary_detail::DeviceMode;

const VocAuxAsrV1* torch_asr() {
    if (gpu::disabled()) return nullptr;
    static const auto* api = []() -> const VocAuxAsrV1* {
        auto library = gpu::RuntimeLibrary::open_engine(VOC_INFERENCE_TORCH_ASR);
        auto open = library.symbol<VocAuxAsrOpen>("voc_torch_asr_v1");
        if (!open) return nullptr;
        const auto* table = open();
        return table && table->create && table->run && table->cancel && table->destroy ? table : nullptr;
    }();
    return api;
}

DeviceMode parse_device(std::string_view device) {
    const auto mode = auxiliary_detail::parse_device_mode(device);
    if (!mode) throw std::invalid_argument("无效的语音推理设备");
    return *mode;
}

struct AuxiliaryDevice {
    const VocAuxAsrV1* api = nullptr;
    std::unique_ptr<void, void (*)(void*)> handle{nullptr, [](void*) {}};
    std::filesystem::path model_path;
    bool cantonese_model = false;
    auxiliary_detail::SessionState state;

    AuxiliaryDevice(const std::filesystem::path& path, bool cantonese, std::string_view device)
        : model_path(path), cantonese_model(cantonese), state(parse_device(device)) {
        if (state.mode() == DeviceMode::Cpu) return;
        char error[2048]{};
        if (state.wants_plugin() && (api = torch_asr())) {
            handle = {api->create(path.c_str(), cantonese, error, sizeof(error)), api->destroy};
        }
        if (handle) {
            state.mark_created();
            return;
        }
        const char* reason = error[0] != '\0' ? error : "voc_torch_gpu.dll 缺少语音推理入口或 CUDA 不可用";
        state.mark_unavailable(reason);
        if (!state.cpu_fallback_allowed()) throw std::runtime_error(reason);
    }

    bool using_cuda() const noexcept { return handle != nullptr; }

    // Stop callbacks are already unregistered when this runs, so the retired
    // handle cannot be cancelled concurrently while it is destroyed/rebuilt.
    // Explicit CUDA latches a rebuild failure; automatic mode may use CPU.
    void recover_cancelled_session() {
        handle.reset();
        if (api != nullptr) {
            char fresh_error[2048]{};
            handle = {api->create(model_path.c_str(), cantonese_model, fresh_error, sizeof(fresh_error)), api->destroy};
            if (handle) {
                state.mark_created();
                return;
            }
            state.mark_unavailable("显式 CUDA 语音会话在取消后重建失败：" +
                std::string(fresh_error[0] != '\0' ? fresh_error : "未知原因"));
            return;
        }
        state.mark_unavailable("显式 CUDA 语音会话在取消后重建失败：语音推理入口不可用");
    }

    void require_cpu_fallback_allowed() const {
        if (!state.cpu_fallback_allowed()) {
            throw std::runtime_error(state.failure().empty() ? std::string("显式 CUDA 语音会话不可用") : state.failure());
        }
    }

    // A negative result requests one CPU retry for an automatic session.
    int run(const std::vector<float>& audio, std::stop_token stop, std::span<float> scores,
            std::string* text) {
        if (!handle) return -1;
        char error[2048]{};
        struct Result { std::string* text; std::exception_ptr error; } result{text};
        int rc;
        {
            std::stop_callback cancel(stop, [&] { api->cancel(handle.get()); });
            rc = api->run(handle.get(), audio.data(), audio.size(), scores.data(), scores.size(), &result,
                [](void* p, const char* bytes, std::size_t n) {
                    auto& r = *static_cast<Result*>(p);
                    try { if (r.text) r.text->assign(bytes, n); }
                    catch (...) { r.error = std::current_exception(); }
                }, error, sizeof(error));
        }
        // The stop_callback above has been destroyed (and any in-flight cancel
        // completed) before any handle reset/rebuild below can run.
        if (result.error) {
            if (stop.stop_requested() || rc == 1) recover_cancelled_session();
            std::rethrow_exception(result.error);
        }
        if (stop.stop_requested() || rc == 1) {
            // The plugin's cancel token is scoped to one created session. Retire
            // the cancelled session and prepare a fresh one; the next call must
            // not inherit cancellation. A failed rebuild stays latched here for
            // explicit CUDA, so a later call throws instead of silently using CPU.
            recover_cancelled_session();
            return 1;
        }
        if (rc < 0) {
            if (!state.automatic()) {
                throw std::runtime_error(error[0] != '\0' ? error : "CUDA 语音推理失败");
            }
            handle.reset();
            state.mark_unavailable(error[0] != '\0' ? error : "CUDA 语音推理失败");
        }
        return rc;
    }
};
} // namespace

struct SpeechActivitySession::Impl {
    Impl(const std::string& path, std::string_view target) : path(path), device(to_path(path), false, target) {
        if (!device.handle) model = std::make_unique<vocsp::SileroVad>(path);
    }
    std::string path;
    AuxiliaryDevice device;
    std::unique_ptr<vocsp::SileroVad> model;
};

SpeechActivitySession::SpeechActivitySession(const std::string& path, std::string_view target)
    : impl_(std::make_unique<Impl>(path, target)) {}
SpeechActivitySession::~SpeechActivitySession() = default;
bool SpeechActivitySession::using_cuda() const noexcept { return impl_->device.using_cuda(); }
bool SpeechActivitySession::probabilities(const std::vector<float>& audio, std::vector<float>& output,
                                          std::stop_token stop) {
    if (stop.stop_requested()) return false;
    if (using_cuda()) {
        output.resize(audio.size() / 512);
        const int rc = impl_->device.run(audio, stop, output, nullptr);
        if (rc >= 0) return rc == 0;
    }
    // Automatic mode may fall back to CPU here; explicit CUDA with a lost or
    // unrebuilt handle throws its latched failure instead.
    impl_->device.require_cpu_fallback_allowed();
    if (!impl_->model) impl_->model = std::make_unique<vocsp::SileroVad>(impl_->path);
    return impl_->model->probabilities(audio, output, stop);
}

bool speech_probabilities(const std::string& model_path, const std::vector<float>& mono_16k,
                         std::vector<float>& probs, std::string& error, std::string_view device) {
    try {
        if (mono_16k.empty()) {
            error = "音频为空";
            return false;
        }
        // R20：--cpu 时由调用方显式传 "cpu"，不得先按 Auto 创建 GPU 会话。
        return SpeechActivitySession(model_path, device).probabilities(mono_16k, probs);
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
}

struct CantoneseSession::Impl {
    Impl(const std::filesystem::path& path, std::string_view target) : path(path), device(path, true, target) {
        if (!device.handle) model = std::make_unique<vocsp::UniAsr>(path);
    }
    std::filesystem::path path;
    AuxiliaryDevice device;
    std::unique_ptr<vocsp::UniAsr> model;
};

CantoneseSession::CantoneseSession(const std::filesystem::path& path, std::string_view target)
    : impl_(std::make_unique<Impl>(path, target)) {}
CantoneseSession::~CantoneseSession() = default;
bool CantoneseSession::using_cuda() const noexcept { return impl_->device.using_cuda(); }
std::string CantoneseSession::transcribe(const std::vector<float>& audio, std::stop_token stop) {
    if (stop.stop_requested()) return {};
    if (using_cuda()) {
        std::string text;
        const int rc = impl_->device.run(audio, stop, {}, &text);
        if (rc >= 0) return rc ? std::string{} : text;
    }
    impl_->device.require_cpu_fallback_allowed();
    if (!impl_->model) impl_->model = std::make_unique<vocsp::UniAsr>(impl_->path);
    return impl_->model->transcribe(audio, stop);
}

struct PunctuationSession::Impl {
    Impl(const std::filesystem::path& path, std::string_view device) : model(path, device) {}
    vocsp::AsrPunctuation model;
};

PunctuationSession::PunctuationSession(const std::filesystem::path& path, std::string_view device)
    : impl_(std::make_unique<Impl>(path, device)) {}
bool PunctuationSession::using_directml() const noexcept { return impl_->model.using_directml(); }
PunctuationSession::~PunctuationSession() = default;
std::string PunctuationSession::restore(const std::string& text) { return impl_->model.restore(text); }

bool cantonese_asr_available() { return vocsp::uniasr_supported(); }
}
}
