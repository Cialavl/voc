export module voc.workflows.transcription.gsv_asr;
import std;
import voc.inference.whisper;

export extern "C++" {

namespace voc::vocsp {

struct GsvAsrOptions {
    std::string input_dir;
    std::string output_dir;
    std::string whisper_model;
    std::string vad_model;
    std::string language = "auto";
    std::string device = "auto";
    std::string ct2_model;
    std::string precision = "auto";
    std::string ct2_preset;
    std::string funasr_variant;
    std::string funasr_models;
};

struct GsvAsrProgress {
    std::size_t finished = 0;
    std::size_t total = 0;
    std::string file;
    std::string error;
    std::string backend;
    std::string note;
};

struct GsvAsrResult {
    std::size_t succeeded = 0;
    std::size_t failed = 0;
    std::string manifest;
    bool cancelled = false;
};

struct Transcription {
    std::string backend;
    AsrResult result;
};

Transcription transcribe_file(const std::string& path, const std::string& model,
                              const std::string& language, bool force_cpu);
GsvAsrOptions default_gsv_asr_options();
std::span<const std::string_view> funasr_nano_languages();
GsvAsrResult run_gsv_asr(const GsvAsrOptions& options, std::stop_token stop = {},
                        const std::function<void(const GsvAsrProgress&)>& progress = {});

} // namespace voc::vocsp

}
