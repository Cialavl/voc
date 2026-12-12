module;
#include <windows.h>
#ifdef GSV_HAVE_SNDFILE
#include <sndfile.h>
#endif

module gsv.core;
import std;
import voc.audio.ffmpeg;
import voc.audio.media_foundation;
import voc.audio.wav;
import gsv.paths;
import gsv.utf8.paths;

extern "C++" {
namespace gsv::core {
namespace {
std::string lower_extension(const std::filesystem::path& path) {
    std::string ext = utf8::to_utf8(path.extension());
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return ext;
}

}

bool is_wav_path(const std::filesystem::path& path) { return voc::audio::is_wav_path(path); }
bool media_foundation_available() { return voc::audio::media_foundation_available(); }

static std::optional<DecodedAudio> decode_with_av(const std::filesystem::path& path, bool preserve_channels,
                                                 const char* demuxer, std::string format) {
    static const auto module_path = executable_dir() / L"media" / L"gsv_audio_av.dll";
    static const auto module = LoadLibraryExW(module_path.c_str(), nullptr,
                                              LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
    static const auto decode = module ? reinterpret_cast<GsvDecodeAudio>(GetProcAddress(module, "gsv_decode_audio_v1"))
                                      : nullptr;
    if (!decode) return std::nullopt;
    struct Sink { WavAudio audio; std::exception_ptr error; } sink;
    const auto append = [](void* target, const float* samples, int frames, int channels, int rate, std::uint32_t mask) {
        auto& state = *static_cast<Sink*>(target);
        try {
            auto& audio = state.audio;
            audio.channels = channels;
            audio.sample_rate = rate;
            audio.channel_mask = mask;
            audio.samples.insert(audio.samples.end(),samples,samples+static_cast<std::size_t>(frames)*channels);
            audio.frames += frames;
            return true;
        } catch (...) {
            state.error = std::current_exception();
            return false;
        }
    };
    const auto result = decode(utf8::to_utf8(path).c_str(), demuxer, append, &sink);
    if (sink.error) std::rethrow_exception(sink.error);
    if (result < 0 || !sink.audio.frames) return std::nullopt;
    auto& audio = sink.audio;
    return DecodedAudio{audio.sample_rate, preserve_channels ? audio.channels : 1, std::move(format),
                        preserve_channels ? std::move(audio.samples) : mix_to_mono(audio),
                        preserve_channels ? audio.channel_mask : 0u};
}

#ifdef GSV_HAVE_SNDFILE
static std::optional<DecodedAudio> decode_with_sndfile(const std::filesystem::path& path, bool preserve_channels,
                                                      int expected_format) {
    SF_INFO info{};
    const std::unique_ptr<SNDFILE, decltype(&sf_close)> file(sf_wchar_open(path.c_str(), SFM_READ, &info), &sf_close);
    if (!file || (info.format & SF_FORMAT_TYPEMASK) != expected_format) return std::nullopt;
    const std::string format = expected_format == SF_FORMAT_MPEG ? "mp3" : "ogg";
    if (info.samplerate <= 0 || info.channels < 1 || info.channels > 256)
        throw std::runtime_error("无效的音频采样率或声道数：" + utf8::to_utf8(path));
    constexpr sf_count_t block = 4096;
    std::vector<float> buffer(block * info.channels);
    WavAudio audio;
    audio.sample_rate = info.samplerate;
    audio.channels = info.channels;
    for (sf_count_t frames; (frames = sf_readf_float(file.get(), buffer.data(), block)) > 0;)
        audio.samples.insert(audio.samples.end(), buffer.begin(), buffer.begin() + frames * info.channels);
    if (sf_error(file.get()) || audio.samples.empty()) throw std::runtime_error("音频解码失败：" + utf8::to_utf8(path));
    audio.frames = audio.samples.size() / info.channels;
    return DecodedAudio{info.samplerate, preserve_channels ? info.channels : 1, format,
                        preserve_channels ? std::move(audio.samples) : mix_to_mono(audio)};
}
#endif

static DecodedAudio decode_audio_impl(const std::filesystem::path& path, bool preserve_channels) {
    const auto decode_wav = [&] {
        WavAudio wav = read_wav(path);
        DecodedAudio result;
        result.sample_rate = wav.sample_rate;
        result.channels = preserve_channels ? wav.channels : 1;
        if (preserve_channels) result.channel_mask = wav.channel_mask;
        result.format = "wav";
        result.samples = preserve_channels ? std::move(wav.samples) : mix_to_mono(wav);
        return result;
    };
    if (is_wav_path(path)) return decode_wav();
    const auto extension = lower_extension(path);
    const char* demuxer = nullptr;
    if (extension == ".m4a" || extension == ".mp4") demuxer = "mov";
    else if (extension == ".aac") demuxer = "aac";
    else if (extension == ".wma") demuxer = "asf";
    else if (preserve_channels && (extension == ".ogg" || extension == ".oga" || extension == ".opus"))
        demuxer = "ogg";
    if (demuxer) {
        if (auto decoded = decode_with_av(path,preserve_channels,demuxer,extension.substr(1))) return std::move(*decoded);
    }
#ifdef GSV_HAVE_SNDFILE
    if (extension == ".ogg" || extension == ".oga" || extension == ".opus" || extension == ".mp3") {
        const int format = extension == ".mp3" ? SF_FORMAT_MPEG : SF_FORMAT_OGG;
        if (auto audio = decode_with_sndfile(path, preserve_channels, format)) return std::move(*audio);
    }
#endif
    try {
        auto media = voc::audio::decode_media_foundation(path, {.preserve_channels = preserve_channels});
        log::info("音频解码: {}（{} Hz，源 {} 通道，Media Foundation {}）", utf8::to_utf8(path),
                  media.sample_rate, media.source_channels,
                  media.format == voc::audio::MediaSampleFormat::Float32 ? "float32" : "PCM16");
        return {media.sample_rate, media.channels, extension.empty() ? extension : extension.substr(1),
                std::move(media.samples), media.channel_mask};
    } catch (const std::exception&) {
        // 扩展名不是 wav、但内容其实是 RIFF/WAVE（用户误命名等）→ 回退 WAV 解码（warn）
        if (voc::audio::has_wav_header(path)) {
            try {
                auto result = decode_wav();
                log::warn("音频文件扩展名不是 .wav 但内容是 RIFF/WAVE，已按 WAV 解码：{}", utf8::to_utf8(path));
                return result;
            } catch (const std::exception&) {
                // 回退失败则保留 MF 的错误（更有信息量）
            }
        }
        throw;
    }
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
