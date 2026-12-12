module gsv.core;
import std;
import voc.audio.ffmpeg;
import voc.audio.wav;
import gsv.paths;
import gsv.utf8.paths;

extern "C++" {
namespace gsv::core {
bool is_wav_path(const std::filesystem::path& path) { return voc::audio::is_wav_path(path); }

static DecodedAudio decode_audio_impl(const std::filesystem::path& path, bool preserve_channels) {
    WavAudio audio;
    std::string format = "wav";
    if (is_wav_path(path)) {
        audio = read_wav(path);
    } else {
        auto decoded = voc::audio::decode_media(path, 0, true);
        audio.channels = decoded.channels;
        audio.sample_rate = decoded.sample_rate;
        audio.channel_mask = decoded.channel_mask;
        audio.frames = decoded.samples.size() / decoded.channels;
        audio.samples = std::move(decoded.samples);
        format = utf8::to_utf8(path.extension());
        if (format.starts_with('.')) format.erase(0, 1);
        std::ranges::transform(format, format.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    }
    return {audio.sample_rate, preserve_channels ? audio.channels : 1, std::move(format),
            preserve_channels ? std::move(audio.samples) : mix_to_mono(audio),
            preserve_channels ? audio.channel_mask : 0u};
}

DecodedAudio decode_audio(const std::filesystem::path& path) {
    return decode_audio_impl(clean_input_path(path), false);
}

DecodedAudio decode_audio_channels(const std::filesystem::path& path) {
    return decode_audio_impl(clean_input_path(path), true);
}

std::vector<float> decode_audio_mono(const std::filesystem::path& path, std::int64_t* sample_rate) {
    DecodedAudio decoded = decode_audio(path);
    if (sample_rate != nullptr) {
        *sample_rate = static_cast<std::int64_t>(decoded.sample_rate);
    }
    return std::move(decoded.samples);
}

}  // namespace gsv::core
} // extern "C++"
