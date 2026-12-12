export module voc.models.whisper.common.types;
import std;

export extern "C++" {

namespace voc::whisper {

struct AsrToken {
    std::string text;
    double start = 0.0;
    double end = 0.0;
};

struct AsrResult {
    std::string text;
    std::vector<AsrToken> tokens;
    double seconds = 0.0;
    std::string language;
};

struct WhisperDecodeOptions {
    int beam_size = 1;
    bool token_timestamps = true;
    int num_threads = 0;
    std::stop_token stop;
    bool defer_chinese_decode = false;
};

inline constexpr int sample_rate = 16000;

} // namespace voc::whisper

}
