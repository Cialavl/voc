export module voc.models.whisper.ggml;
import std;
export import voc.models.whisper.common.types;

export extern "C++" {

struct whisper_context;

namespace voc::whisper::ggml {

struct FreeContext {
    void operator()(whisper_context* context) const noexcept;
};

using Session = std::unique_ptr<whisper_context, FreeContext>;

struct Decode {
    int beam_size = 1;
    bool token_timestamps = true;
    int threads = 0;
    bool (*stop)(void*) = nullptr;
    void* stop_context = nullptr;
};

Session open(const std::filesystem::path& file, bool cuda);
bool transcribe(const Session& session, std::span<const float> samples, const char* language,
                const Decode& options, AsrResult& result, std::string& error);
bool transcribe_cpu(const Session& session, std::span<const float> samples, const std::string& language,
                    const WhisperDecodeOptions& options, AsrResult& result, std::string& error);
std::vector<std::string> languages();
bool supports_language(std::string_view language);

} // namespace voc::whisper::ggml

}
