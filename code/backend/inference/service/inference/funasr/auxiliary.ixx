export module voc.inference.service.asr_auxiliary;
import std;

export extern "C++" {

namespace voc::inference {
class SpeechActivitySession {
public:
    explicit SpeechActivitySession(const std::string& model_path, std::string_view device = "auto");
    bool using_cuda() const noexcept;
    ~SpeechActivitySession();
    bool probabilities(const std::vector<float>& audio, std::vector<float>& output,
                       std::stop_token stop = {});

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

bool speech_probabilities(const std::string& model_path, const std::vector<float>& audio,
                          std::vector<float>& output, std::string& error,
                          std::string_view device = "auto");

class CantoneseSession {
public:
    explicit CantoneseSession(const std::filesystem::path& models, std::string_view device = "auto");
    bool using_cuda() const noexcept;
    ~CantoneseSession();
    std::string transcribe(const std::vector<float>& audio, std::stop_token stop);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class PunctuationSession {
public:
    explicit PunctuationSession(const std::filesystem::path& model, std::string_view device = "auto");
    bool using_directml() const noexcept;
    ~PunctuationSession();
    std::string restore(const std::string& text);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

bool cantonese_asr_available();
}

}
