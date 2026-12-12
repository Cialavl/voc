export module voc.models.whisper.ctranslate2;
import std;
export import voc.models.whisper.common.types;

export extern "C++" {

namespace voc::whisper::ct2 {

inline constexpr int segment_frames = 3000;
inline constexpr std::size_t decode_text_capacity = 65536;

struct Decoded {
    std::string text;
    std::string language;
};

struct Decoder {
    int mel_bins = 0;
    std::string device;
    std::string precision;
    bool multilingual = true;
    bool can_defer = false;
    std::function<Decoded(std::span<const float>, const std::string&, bool)> forward;
};

} // namespace voc::whisper::ct2

namespace voc::whisper::ct2 {

inline constexpr int transcription_beam_size = 5;

template<class DetectLanguage, class HasToken>
std::vector<std::string> transcription_prompt(std::string& language, bool multilingual, bool defer_chinese,
                                               DetectLanguage detect, HasToken has_token) {
    std::vector<std::string> prompt{"<|startoftranscript|>"};
    if (multilingual) {
        if (language == "auto") {
            const auto token = detect();
            language = token.substr(2, token.size() - 4);
            if (defer_chinese && (language == "zh" || language == "yue")) return {};
        }
        auto token = "<|" + language + "|>";
        if (!has_token(token)) throw std::invalid_argument("Selected language is unsupported by this Whisper model");
        prompt.push_back(std::move(token));
        prompt.push_back("<|transcribe|>");
    } else {
        language = "en";
    }
    prompt.push_back("<|notimestamps|>");
    return prompt;
}

// Reverse the Whisper byte-level vocabulary mapping.
inline std::string decode_bytes(const std::vector<std::string>& tokens) {
    static constexpr auto byte_decoder = [] {
        std::array<unsigned char, 324> bytes{};
        unsigned next = 256;
        for (unsigned i = 0; i < 256; ++i) {
            const bool visible = (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || i >= 174;
            bytes[visible ? i : next++] = static_cast<unsigned char>(i);
        }
        return bytes;
    }();
    std::string text;
    for (const auto& token : tokens) {
        if (token.starts_with("<|") && token.ends_with("|>")) continue;
        for (std::size_t i = 0; i < token.size();) {
            unsigned cp = static_cast<unsigned char>(token[i++]);
            if ((cp & 0xe0) == 0xc0 && i < token.size()) {
                cp = ((cp & 0x1f) << 6) | (static_cast<unsigned char>(token[i++]) & 0x3f);
            }
            if (cp >= byte_decoder.size()) throw std::runtime_error("Unexpected Whisper byte-level token");
            text.push_back(static_cast<char>(byte_decoder[cp]));
        }
    }
    return text;
}

} // namespace voc::whisper::ct2

namespace voc::whisper::ct2 {

void validate_model_directory(const std::filesystem::path& folder);

struct WhisperModel {
    explicit WhisperModel(Decoder decoder);
    ~WhisperModel();

    bool is_multilingual() const;
    bool using_cuda() const;
    std::string backend_name() const;
    AsrResult transcribe(std::span<const float> mono_16k, const std::string& language,
                         const WhisperDecodeOptions& options) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace voc::whisper::ct2

}
