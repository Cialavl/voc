module;
#include "auxiliary_gpu.h"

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

struct AuxiliaryDevice {
    const VocAuxAsrV1* api = nullptr;
    std::unique_ptr<void, void (*)(void*)> handle{nullptr, [](void*) {}};
    bool automatic;

    AuxiliaryDevice(const std::filesystem::path& path, bool cantonese, std::string_view device)
        : automatic(device == "auto") {
        if (device == "cpu") return;
        if (!automatic && device != "cuda") throw std::invalid_argument("无效的语音推理设备");
        char error[2048]{};
        if ((api = torch_asr())) {
            handle = {api->create(path.c_str(), cantonese, error, sizeof(error)), api->destroy};
        }
        if (!handle && !automatic)
            throw std::runtime_error(*error ? error : "voc_torch_gpu.dll 缺少语音推理入口或 CUDA 不可用");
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
        if (result.error) std::rethrow_exception(result.error);
        if (stop.stop_requested()) return 1;
        if (rc < 0) {
            if (!automatic) throw std::runtime_error(error);
            handle.reset();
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
bool SpeechActivitySession::using_cuda() const noexcept { return bool(impl_->device.handle); }
bool SpeechActivitySession::probabilities(const std::vector<float>& audio, std::vector<float>& output,
                                          std::stop_token stop) {
    if (stop.stop_requested()) return false;
    if (using_cuda()) {
        output.resize(audio.size() / 512);
        const int rc = impl_->device.run(audio, stop, output, nullptr);
        if (rc >= 0) return rc == 0;
    }
    if (!impl_->model) impl_->model = std::make_unique<vocsp::SileroVad>(impl_->path);
    return impl_->model->probabilities(audio, output, stop);
}

bool speech_probabilities(const std::string& model_path, const std::vector<float>& mono_16k,
                         std::vector<float>& probs, std::string& error) {
    try {
        if (mono_16k.empty()) {
            error = "音频为空";
            return false;
        }
        return SpeechActivitySession(model_path).probabilities(mono_16k, probs);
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
bool CantoneseSession::using_cuda() const noexcept { return bool(impl_->device.handle); }
std::string CantoneseSession::transcribe(const std::vector<float>& audio, std::stop_token stop) {
    if (stop.stop_requested()) return {};
    if (using_cuda()) {
        std::string text;
        const int rc = impl_->device.run(audio, stop, {}, &text);
        if (rc >= 0) return rc ? std::string{} : text;
    }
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
