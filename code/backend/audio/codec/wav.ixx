export module voc.audio.wav;
import std;

export namespace voc::audio {
struct WavHeader {
    int sample_rate;
    int channels;
    int bits;
    std::size_t frames;
    int format;
    std::uint32_t channel_mask;
};
struct WavSamples {
    WavHeader header;
    std::vector<float> samples;
};

bool is_wav_path(const std::filesystem::path& path);
bool has_wav_header(const std::filesystem::path& path);
WavHeader read_wav_header(const std::filesystem::path& path);
WavSamples read_wav_interleaved(const std::filesystem::path& path);
WavSamples read_wav_mono(const std::filesystem::path& path);
// Sum source samples before rounding to float, as used by RVC input decoding.
WavSamples read_wav_mono_precise(const std::filesystem::path& path);

void write_wav_pcm16(const std::filesystem::path& path, std::span<const std::int16_t> samples,
                     int rate, int channels = 1);
void write_wav_pcm16(const std::filesystem::path& path, std::span<const float> samples,
                     int rate, int channels = 1, const std::function<std::int16_t(float)>& quantize = {});
void write_wav_pcm24(const std::filesystem::path& path, std::span<const std::int32_t> samples,
                     int rate, int channels = 1);
void write_wav_float32(const std::filesystem::path& path, std::span<const float> samples,
                       int rate, int channels = 1);
}
