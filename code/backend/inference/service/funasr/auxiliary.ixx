export module voc.inference.service.asr_auxiliary;
import std;

export extern "C++" {

namespace voc::inference {
class SpeechActivitySession {
public:
    explicit SpeechActivitySession(const std::string& model_path);
    ~SpeechActivitySession();
    bool probabilities(const std::vector<float>& audio, std::vector<float>& output,
                       std::stop_token stop = {});

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

bool speech_probabilities(const std::string& model_path, const std::vector<float>& audio,
                          std::vector<float>& output, std::string& error);

class CantoneseSession {
public:
    explicit CantoneseSession(const std::filesystem::path& models);
    ~CantoneseSession();
    std::string transcribe(const std::vector<float>& audio, std::stop_token stop);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class PunctuationSession {
public:
    explicit PunctuationSession(const std::filesystem::path& model);
    ~PunctuationSession();
    std::string restore(const std::string& text);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

bool punctuation_available();
bool cantonese_asr_available();
}

}
