module voc.audio.codec;
import std;
import voc.audio.ffmpeg;
import voc.audio.wav;
import voc.foundation.paths;

extern "C++" {
namespace voc::vocsp {
AudioBuffer decode_audio(const std::string& utf8_path, int target_rate) {
    const auto path = to_path(utf8_path);
    if (audio::is_wav_path(path)) {
        auto result = read_wav(utf8_path);
        resample_linear(result, target_rate);
        return result;
    }
    auto decoded = audio::decode_media(path, target_rate);
    return {decoded.sample_rate, std::move(decoded.samples)};
}
}
}
