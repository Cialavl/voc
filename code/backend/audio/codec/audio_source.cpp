module voc.audio.codec;
import std;
import voc.audio.media_foundation;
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
    try {
        auto decoded = audio::decode_media_foundation(path, {.sample_rate = target_rate,
            .preferred_format = audio::MediaSampleFormat::Pcm16, .allow_format_fallback = false});
        return {decoded.sample_rate, std::move(decoded.samples)};
    } catch (const std::exception& error) {
        throw std::runtime_error(std::format("{}：{}", error.what(), utf8_path));
    }
}
}
}
