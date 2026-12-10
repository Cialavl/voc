module;
#include "lib/inference/models/whisper/common/types.h"

export module voc.inference.whisper;
import std;

export namespace voc::vocsp {

using whisper::AsrResult;
using whisper::AsrToken;
using whisper::WhisperDecodeOptions;

enum class WhisperEngine { Ggml, CTranslate2 };
enum class WhisperDevice { Auto, Cpu, Cuda };

struct WhisperRequest {
    std::string model_path;
    WhisperEngine engine = WhisperEngine::Ggml;
    WhisperDevice device = WhisperDevice::Auto;
    std::string precision = "auto";
    bool require_extended = false;
};

struct WhisperSession {
    static std::unique_ptr<WhisperSession> open(const WhisperRequest& request, std::string& error);
    ~WhisperSession();

    // Samples are 16 kHz mono PCM. Use separate sessions for concurrent calls.
    bool transcribe(std::span<const float> mono_16k, const std::string& language, AsrResult& result,
                    std::string& error, const WhisperDecodeOptions& options = {}) const;
    bool using_gpu() const;
    bool is_multilingual() const;
    std::string backend_name() const;

private:
    WhisperSession();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

std::vector<std::string> whisper_languages();
bool whisper_language_supported(std::string_view language);
bool whisper_backend_available();
bool ct2_backend_available();

} // namespace voc::vocsp
