module voc.inference.service.asr_auxiliary;
import std;
import voc.models.ct_transformer.punctuation.asr_punctuation;
import voc.models.funasr.uniasr_yue.asr_uniasr;
import voc.models.silero_vad.vad;

extern "C++" {
namespace voc::inference {
struct SpeechActivitySession::Impl {
    explicit Impl(const std::string& path) : model(path) {}
    vocsp::SileroVad model;
};

SpeechActivitySession::SpeechActivitySession(const std::string& path) : impl_(std::make_unique<Impl>(path)) {}
SpeechActivitySession::~SpeechActivitySession() = default;
bool SpeechActivitySession::probabilities(const std::vector<float>& audio, std::vector<float>& output,
                                          std::stop_token stop) {
    return impl_->model.probabilities(audio, output, stop);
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
    explicit Impl(const std::filesystem::path& path) : model(path) {}
    vocsp::UniAsr model;
};

CantoneseSession::CantoneseSession(const std::filesystem::path& path) : impl_(std::make_unique<Impl>(path)) {}
CantoneseSession::~CantoneseSession() = default;
std::string CantoneseSession::transcribe(const std::vector<float>& audio, std::stop_token stop) {
    return impl_->model.transcribe(audio, stop);
}

struct PunctuationSession::Impl {
    explicit Impl(const std::filesystem::path& path) : model(path) {}
    vocsp::AsrPunctuation model;
};

PunctuationSession::PunctuationSession(const std::filesystem::path& path) : impl_(std::make_unique<Impl>(path)) {}
PunctuationSession::~PunctuationSession() = default;
std::string PunctuationSession::restore(const std::string& text) { return impl_->model.restore(text); }

bool punctuation_available() { return vocsp::punctuation_runtime_available(); }
bool cantonese_asr_available() { return vocsp::uniasr_supported(); }
}
}
