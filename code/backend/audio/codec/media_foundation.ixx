export module voc.audio.media_foundation;
import std;

export namespace voc::audio {
enum class MediaSampleFormat { Pcm16, Float32 };

struct MediaDecodeOptions {
    int sample_rate = 0; // Zero requests the source rate.
    bool preserve_channels = false;
    MediaSampleFormat preferred_format = MediaSampleFormat::Float32;
    bool allow_format_fallback = true;
};

struct DecodedMedia {
    int sample_rate;
    int channels;
    int source_channels;
    std::uint32_t channel_mask;
    MediaSampleFormat format;
    std::vector<float> samples; // Interleaved in source channel order.
};

bool media_foundation_available();
DecodedMedia decode_media_foundation(const std::filesystem::path& path, const MediaDecodeOptions& options);
}
