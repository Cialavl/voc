module voc.audio.codec;
import std;
import voc.audio.ffmpeg;
import voc.audio.wav;
import voc.foundation.paths;

extern "C++" {
namespace voc::vocsp {
AudioBuffer decode_audio(const std::string& utf8_path, int target_rate) {
    if (target_rate <= 0) throw std::invalid_argument("解码目标采样率必须为正");
    const auto path = to_path(utf8_path);
    if (audio::is_wav_path(path)) {
        auto result = read_wav(utf8_path);
        // Linear interpolation is only safe for upsampling/same-rate paths.
        // Downsampling needs the anti-alias low-pass in resample_sinc.
        if (target_rate > 0 && target_rate < result.sample_rate) resample_sinc(result, target_rate);
        else resample_linear(result, target_rate);
        return result;
    }
    auto decoded = audio::decode_media(path, target_rate);
    return {decoded.sample_rate, std::move(decoded.samples)};
}
}
}
