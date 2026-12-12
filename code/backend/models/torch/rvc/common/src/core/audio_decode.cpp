module;
#include <torch/types.h>
#include <cstdio>

module rvc.core.api;
import std;
import rvc.core;
import voc.audio.media_foundation;
import voc.audio.wav;

extern "C++" {
namespace rvc::core {
bool is_wav_input(const std::filesystem::path& path) { return voc::audio::is_wav_path(path); }
bool media_foundation_available() { return voc::audio::media_foundation_available(); }

static std::expected<Audio, std::string> load_audio_impl(const std::filesystem::path& path, bool preserve_channels) {
    const auto load_wave = preserve_channels ? load_wav_channels : load_wav;
    if (is_wav_input(path)) {
        // WAV 原路径：行为/数值完全不变（也不依赖 Media Foundation）。
        return load_wave(path);
    }
    try {
        const auto decoded = voc::audio::decode_media_foundation(path, {
            .preserve_channels = preserve_channels,
            .preferred_format = preserve_channels ? voc::audio::MediaSampleFormat::Float32
                                                  : voc::audio::MediaSampleFormat::Pcm16});
        const auto display = path.u8string();
        std::println(stderr, "[rvc] 音频解码：{}（{} Hz，源 {} 通道，Media Foundation {}）",
            reinterpret_cast<const char*>(display.c_str()), decoded.sample_rate, decoded.source_channels,
            decoded.format == voc::audio::MediaSampleFormat::Float32 ? "float32" : "PCM16");
        Audio audio;
        audio.sample_rate = decoded.sample_rate;
        audio.samples = from_vector(decoded.samples);
        if (preserve_channels) {
            audio.samples = audio.samples.reshape({-1, decoded.channels}).transpose(0, 1);
        }
        return audio;
    } catch (const std::exception& mf_error) {
        // 扩展名不是 .wav、但内容其实是 RIFF/WAVE（用户误命名等）→ 回退 WAV 解码。
        if (voc::audio::has_wav_header(path)) {
            if (auto fallback = load_wave(path); fallback) {
                std::println(stderr,
                             "[rvc] 警告：文件扩展名不是 .wav 但内容是 RIFF/WAVE，已按 WAV 解码：{}",
                             reinterpret_cast<const char*>(path.u8string().c_str()));
                return fallback;
            }
        }
        return std::unexpected(std::string{"failed to decode audio: "} + mf_error.what());
    }
}

std::expected<Audio, std::string> load_audio(const std::filesystem::path& path) {
    return load_audio_impl(path, false);
}

std::expected<Audio, std::string> load_audio_channels(const std::filesystem::path& path) {
    return load_audio_impl(path, true);
}

}  // namespace rvc::core
} // extern "C++"
