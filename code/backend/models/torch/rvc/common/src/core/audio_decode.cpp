module;
#include <torch/types.h>
#include <cstdio>

module rvc.core.api;
import std;
import rvc.core;
import voc.audio.ffmpeg;
import voc.audio.wav;

extern "C++" {
namespace rvc::core {
bool is_wav_input(const std::filesystem::path& path) { return voc::audio::is_wav_path(path); }

static std::expected<Audio, std::string> load_audio_impl(const std::filesystem::path& path, bool preserve_channels) {
    if (is_wav_input(path)) return preserve_channels ? load_wav_channels(path) : load_wav(path);
    try {
        const auto decoded = voc::audio::decode_media(path, 0, preserve_channels);
        const auto display = path.u8string();
        std::println(stderr, "[rvc] 音频解码：{}（{} Hz，源 {} 通道，FFmpeg）",
            reinterpret_cast<const char*>(display.c_str()), decoded.sample_rate, decoded.source_channels);
        Audio audio;
        audio.sample_rate = decoded.sample_rate;
        audio.samples = from_vector(decoded.samples);
        if (preserve_channels)
            audio.samples = audio.samples.reshape({-1, decoded.channels}).transpose(0, 1);
        return audio;
    } catch (const std::exception& error) {
        return std::unexpected(error.what());
    }
}

std::expected<Audio, std::string> load_audio(const std::filesystem::path& path) {
    return load_audio_impl(path, false);
}

std::expected<Audio, std::string> load_audio_channels(const std::filesystem::path& path) {
    return load_audio_impl(path, true);
}
}
}
