export module rvc.io.format;
import std;

// RVC 输出音频格式合同。
//
// 这是纯项目接口：不包含或导出第三方张量类型，服务和 GPU ABI 只依赖本模块
// 即可做输出格式映射；实际解码/写盘仍在 rvc.io / rvc 后端实现中。
//
// WAV：纯 C++ 写出 16-bit PCM / 24-bit PCM / 32-bit float；
// FLAC / MP3 / M4A：Windows Media Foundation（SinkWriter）转码，不新增链接依赖。

export extern "C++" {

namespace rvc::io {

enum class AudioFormat { Wav, Flac, Mp3, M4a };

/// "wav"/"flac"/"mp3"/"m4a"（大小写不敏感）；未知返回 nullopt。
inline std::optional<AudioFormat> parse_audio_format(std::string_view text) {
    std::string value(text);
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (value == "wav" || value == ".wav") return AudioFormat::Wav;
    if (value == "flac" || value == ".flac") return AudioFormat::Flac;
    if (value == "mp3" || value == ".mp3") return AudioFormat::Mp3;
    if (value == "m4a" || value == ".m4a" || value == "aac" || value == ".aac") return AudioFormat::M4a;
    return std::nullopt;
}

/// 小写扩展名（wav/flac/mp3/m4a）。
inline std::string_view audio_format_name(AudioFormat format) {
    switch (format) {
        case AudioFormat::Wav: return "wav";
        case AudioFormat::Flac: return "flac";
        case AudioFormat::Mp3: return "mp3";
        case AudioFormat::M4a: return "m4a";
    }
    return "wav";
}

/// Media Foundation 编码能力探测明细：对 flac/mp3/m4a 各试写 0.05s 静音。
struct FormatProbeResult {
    std::string format;
    bool available = false;
    std::string detail;
};

}  // namespace rvc::io

}
