module voc.audio.buffer.audio_clip;
import std;
import voc.audio.wav;
import voc.foundation.paths;

extern "C++" {
namespace voc {
void AudioClip::clear() {
    sample_rate = 0;
    source_channels = 1;
    samples.clear();
}

bool AudioClip::load(const std::string& path) {
    clear();
    try {
        auto wav = audio::read_wav_mono(to_path(path));
        if (wav.samples.empty()) return false;
        sample_rate = wav.header.sample_rate;
        source_channels = wav.header.channels;
        samples = std::move(wav.samples);
        return true;
    } catch (const std::runtime_error&) {
        return false;
    }
}

float wav_duration(const std::string& path) {
    WavInfo info;
    return wav_info(path, info) ? info.seconds : 0.0f;
}

bool wav_info(const std::string& path, WavInfo& out) {
    out = {};
    try {
        const auto header = audio::read_wav_header(to_path(path));
        out = {header.sample_rate, header.channels, header.bits, static_cast<float>(header.frames) / header.sample_rate};
        return true;
    } catch (const std::runtime_error&) {
        return false;
    }
}
} // namespace voc
} // extern "C++"
