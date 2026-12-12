module;
#include "ffmpeg_api.h"

module voc.audio.ffmpeg;
import std;

namespace voc::audio {
DecodedMedia decode_media(const std::filesystem::path& path, int rate, bool preserve_channels) {
    struct Sink { DecodedMedia audio; std::exception_ptr error; } sink;
    const auto append = [](void* user, const float* data, int frames, int channels, int rate,
                           std::uint32_t mask, int source_channels) noexcept {
        auto& out = *static_cast<Sink*>(user);
        try {
            auto& audio = out.audio;
            audio.channels = channels;
            audio.sample_rate = rate;
            audio.channel_mask = mask;
            audio.source_channels = source_channels;
            audio.samples.insert(audio.samples.end(), data, data + static_cast<std::size_t>(frames) * channels);
            return true;
        } catch (...) {
            out.error = std::current_exception();
            return false;
        }
    };
    const auto utf8 = path.u8string();
    const auto* name = reinterpret_cast<const char*>(utf8.c_str());
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec))
        throw std::runtime_error(std::format("FFmpeg 解码失败：{}（文件不存在或不可读）", name));
    std::array<char, 256> error{};
    const int rc = voc_decode_audio_v1(name, rate, preserve_channels, append, &sink, error.data(), error.size());
    if (sink.error) std::rethrow_exception(sink.error);
    if (rc < 0 || sink.audio.samples.empty())
        throw std::runtime_error(std::format("FFmpeg 解码失败：{}（{}）", name,
                                            rc < 0 ? error.data() : "音频流为空"));
    return std::move(sink.audio);
}

void encode_m4a(const std::filesystem::path& path, std::span<const float> samples, int channels,
                int rate, int kbps, const std::string& codec, int quality) {
    if ((channels != 1 && channels != 2) || samples.empty() || samples.size() % channels)
        throw std::invalid_argument("M4A 编码需要完整的单声道或双声道音频帧");
    const auto utf8 = path.u8string();
    const auto* name = reinterpret_cast<const char*>(utf8.c_str());
    std::array<char, 256> error{};
    if (voc_encode_m4a_v1(name, samples.data(), samples.size() / channels, channels, rate, kbps,
                          codec.c_str(), quality, error.data(), error.size()) < 0)
        throw std::runtime_error(std::format("FFmpeg M4A 编码失败：{}（{}，{}）", name, codec, error.data()));
}
}
