module gsv.core;
import std;
import voc.audio.wav;

extern "C++" {
namespace gsv::core {
namespace {
std::span<const float> interleaved(std::span<const float> samples, std::size_t frames, int channels) {
    if (channels <= 0 || frames > samples.size() / channels)
        throw std::invalid_argument("WAV 样本数与帧数或声道数不符");
    return samples.first(frames * channels);
}

void create_output_directory(const std::filesystem::path& path) {
    if (!path.parent_path().empty()) std::filesystem::create_directories(path.parent_path());
}
}

void write_wav_pcm16(const std::filesystem::path& path, std::span<const float> samples, std::size_t frames,
                     const WavSpec& spec) {
    create_output_directory(path);
    voc::audio::write_wav_pcm16(path, interleaved(samples, frames, spec.channels), spec.sample_rate, spec.channels,
                                [mode = spec.conversion](float sample) { return pcm16_sample(sample, mode); });
}

void write_wav_float32(const std::filesystem::path& path, std::span<const float> samples, std::size_t frames,
                       const WavSpec& spec) {
    create_output_directory(path);
    voc::audio::write_wav_float32(path, interleaved(samples, frames, spec.channels), spec.sample_rate, spec.channels);
}

WavAudio read_wav(const std::filesystem::path& path) {
    auto decoded = voc::audio::read_wav_interleaved(path);
    const auto& info = decoded.header;
    return {info.sample_rate, info.channels, info.bits, info.format, info.frames,
            std::move(decoded.samples), info.channel_mask};
}

std::vector<float> mix_to_mono(const WavAudio& audio) {
    if (audio.channels <= 1) {
        return audio.samples;
    }
    std::vector<float> mono(audio.frames, 0.0F);
    for (std::size_t frame = 0; frame < audio.frames; ++frame) {
        double sum = 0.0;
        for (int ch = 0; ch < audio.channels; ++ch) {
            sum += audio.samples[frame * static_cast<std::size_t>(audio.channels) + static_cast<std::size_t>(ch)];
        }
        mono[frame] = static_cast<float>(sum / static_cast<double>(audio.channels));
    }
    return mono;
}

}  // namespace gsv::core
} // extern "C++"
