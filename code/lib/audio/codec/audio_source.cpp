#include "lib/audio/codec/audio_source.h"

#include "lib/foundation/paths/fsutil.h"

#include <windows.h>

#include <mfapi.h>
#include <mfidl.h>
#include <mfreadwrite.h>
#include <wrl/client.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace voc::vocsp {
namespace {

using Microsoft::WRL::ComPtr;

void ensure_media_foundation() {
    static std::once_flag once;
    static HRESULT init_result = E_FAIL;
    std::call_once(once, [] { init_result = MFStartup(MF_VERSION, MFSTARTUP_LITE); });
    if (FAILED(init_result)) throw std::runtime_error("Media Foundation 初始化失败");
}

std::string lower_extension(const std::string& path) {
    const auto dot = path.find_last_of('.');
    if (dot == std::string::npos) return {};
    std::string ext = path.substr(dot);
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return ext;
}

// 让 MF 解码器直接输出 24k 单声道 PCM16（AAC/MP3 解码器 + 重采样器都能满足）
HRESULT request_pcm_type(IMFSourceReader* reader, int sample_rate) {
    ComPtr<IMFMediaType> type;
    HRESULT hr = MFCreateMediaType(type.GetAddressOf());
    if (FAILED(hr)) return hr;
    type->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Audio);
    type->SetGUID(MF_MT_SUBTYPE, MFAudioFormat_PCM);
    type->SetUINT32(MF_MT_AUDIO_NUM_CHANNELS, 1);
    type->SetUINT32(MF_MT_AUDIO_SAMPLES_PER_SECOND, static_cast<UINT32>(sample_rate));
    type->SetUINT32(MF_MT_AUDIO_BITS_PER_SAMPLE, 16);
    return reader->SetCurrentMediaType(MF_SOURCE_READER_FIRST_AUDIO_STREAM, nullptr, type.Get());
}

AudioBuffer decode_with_media_foundation(const std::string& utf8_path, int target_rate) {
    ensure_media_foundation();

    ComPtr<IMFSourceReader> reader;
    HRESULT hr = MFCreateSourceReaderFromURL(voc::to_path(utf8_path).c_str(), nullptr, reader.GetAddressOf());
    if (FAILED(hr)) throw std::runtime_error("打开媒体失败（文件损坏或编码不受支持）：" + utf8_path);

    // 必须存在音频流
    ComPtr<IMFMediaType> native;
    hr = reader->GetNativeMediaType(MF_SOURCE_READER_FIRST_AUDIO_STREAM, 0, native.GetAddressOf());
    if (FAILED(hr)) throw std::runtime_error("文件里没有音频流：" + utf8_path);

    hr = request_pcm_type(reader.Get(), target_rate);
    if (FAILED(hr))
        throw std::runtime_error("无法把音频解码为 24kHz PCM（HRESULT 0x" +
                                 std::to_string(static_cast<unsigned long>(hr)) + "）：" + utf8_path);

    AudioBuffer out;
    out.sample_rate = target_rate;

    std::size_t reserve_hint = 0;
    if (ComPtr<IMFMediaType> current; SUCCEEDED(reader->GetCurrentMediaType(MF_SOURCE_READER_FIRST_AUDIO_STREAM,
                                                                           current.GetAddressOf())))
        (void)current;
    out.mono.reserve(reserve_hint);

    std::vector<std::int16_t> chunk;
    for (;;) {
        DWORD flags = 0;
        LONGLONG timestamp = 0;
        ComPtr<IMFSample> sample;
        hr = reader->ReadSample(MF_SOURCE_READER_FIRST_AUDIO_STREAM, 0, nullptr, &flags, &timestamp,
                                sample.GetAddressOf());
        if (FAILED(hr)) throw std::runtime_error("读取音频流失败：" + utf8_path);
        if (flags & MF_SOURCE_READERF_ENDOFSTREAM) break;
        if (!sample) continue;

        ComPtr<IMFMediaBuffer> buffer;
        if (FAILED(sample->ConvertToContiguousBuffer(buffer.GetAddressOf()))) continue;
        BYTE* data = nullptr;
        DWORD length = 0;
        if (FAILED(buffer->Lock(&data, nullptr, &length))) continue;
        const auto count = length / sizeof(std::int16_t);
        chunk.resize(count);
        if (count > 0) std::memcpy(chunk.data(), data, count * sizeof(std::int16_t));
        buffer->Unlock();

        out.mono.reserve(out.mono.size() + count);
        for (const auto v : chunk) out.mono.push_back(static_cast<float>(v) / 32768.0f);
    }

    if (out.mono.empty()) throw std::runtime_error("解码结果为空：" + utf8_path);
    return out;
}

} // namespace

AudioBuffer decode_audio(const std::string& utf8_path, int target_rate) {
    const auto ext = lower_extension(utf8_path);
    AudioBuffer buffer;
    if (ext == ".wav") {
        buffer = read_wav(utf8_path);
    } else {
        buffer = decode_with_media_foundation(utf8_path, target_rate);
    }
    resample_linear(buffer, target_rate);
    return buffer;
}

} // namespace voc::vocsp
