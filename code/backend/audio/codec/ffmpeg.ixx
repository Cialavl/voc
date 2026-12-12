export module voc.audio.ffmpeg;
import std;

export namespace voc::audio {
struct DecodedMedia {
    int sample_rate = 0;
    int channels = 0;
    int source_channels = 0;
    std::uint32_t channel_mask = 0;
    std::vector<float> samples; // Interleaved, in source channel order when preserved.
};

// Zero requests the native rate. Failure is final, including an empty audio stream.
DecodedMedia decode_media(const std::filesystem::path& path, int rate = 0, bool preserve_channels = false);
void encode_m4a(const std::filesystem::path& path, std::span<const float> samples, int channels,
                int rate, int kbps, const std::string& codec = "aac", int quality = 2);
}
