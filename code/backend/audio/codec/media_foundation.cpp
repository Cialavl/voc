module;
#include <windows.h>
#include <mfapi.h>
#include <mfidl.h>
#include <mfreadwrite.h>
#include <wrl/client.h>

module voc.audio.media_foundation;
import std;

namespace voc::audio {
namespace {
using Microsoft::WRL::ComPtr;

// ---- MF GUID / 常量（值同 Windows SDK；本地定义以免引用 extern 符号）----
constexpr GUID kMtMajorType = {0x48eba18e, 0xf8c9, 0x4687, {0xbf, 0x11, 0x0a, 0x74, 0xc9, 0xf9, 0x6a, 0x8f}};
constexpr GUID kMtSubtype = {0xf7e34c9a, 0x42e8, 0x4714, {0xb7, 0x4b, 0xcb, 0x29, 0xd7, 0x2c, 0x35, 0xe5}};
constexpr GUID kMtAudioNumChannels = {0x37e48bf5, 0x645e, 0x4c5b, {0x89, 0xde, 0xad, 0xa9, 0xe2, 0x9b, 0x69, 0x6a}};
constexpr GUID kMtAudioSamplesPerSecond = {0x5faeeae7, 0x0290, 0x4c31, {0x9e, 0x8a, 0xc5, 0x34, 0xf6, 0x8d, 0x9d, 0xba}};
constexpr GUID kMtAudioBitsPerSample = {0xf2deb57f, 0x40fa, 0x4764, {0xaa, 0x33, 0xed, 0x4f, 0x2d, 0x1f, 0xf6, 0x69}};
constexpr GUID kMediaTypeAudio = {0x73647561, 0x0000, 0x0010, {0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71}};
constexpr GUID kAudioFormatFloat = {0x00000003, 0x0000, 0x0010, {0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71}};
constexpr GUID kAudioFormatPcm = {0x00000001, 0x0000, 0x0010, {0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71}};
constexpr GUID kMtAudioChannelMask = {0x55fb5765,0x644a,0x4caf,{0x84,0x79,0x93,0x89,0x83,0xbb,0x15,0x88}};
constexpr auto kFirstAudioStream = MF_SOURCE_READER_FIRST_AUDIO_STREAM;

std::string hresult_text(HRESULT hr) {
    return std::format("0x{:08X}", static_cast<unsigned long>(hr));
}

struct MediaApi {
    decltype(&MFCreateSourceReaderFromURL) create_reader = nullptr;
    decltype(&MFCreateMediaType) create_type = nullptr;
    std::string error;

    MediaApi() {
        // The decoder and its Media Foundation runtime live for the lifetime of the host.
        const auto platform = LoadLibraryExW(L"mfplat.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        const auto reader = LoadLibraryExW(L"mfreadwrite.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!platform || !reader) {
            error = "系统缺少 Media Foundation 运行库（Windows N 版需要 Media Feature Pack）";
            return;
        }
        const auto startup = reinterpret_cast<decltype(&MFStartup)>(GetProcAddress(platform, "MFStartup"));
        create_type = reinterpret_cast<decltype(create_type)>(GetProcAddress(platform, "MFCreateMediaType"));
        create_reader = reinterpret_cast<decltype(create_reader)>(GetProcAddress(reader, "MFCreateSourceReaderFromURL"));
        if (!startup || !create_type || !create_reader) {
            error = "Media Foundation 运行库缺少解码接口";
            return;
        }
        const auto status = startup(MF_VERSION, MFSTARTUP_LITE);
        if (FAILED(status)) error = "Media Foundation 初始化失败（" + hresult_text(status) + "）";
    }
};

const MediaApi& media_api() {
    static const MediaApi api;
    return api;
}

struct ComApartment {
    HRESULT status = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    ~ComApartment() {
        if (SUCCEEDED(status)) CoUninitialize();
    }
};

HRESULT request_output_type(const MediaApi& api, IMFSourceReader& reader, UINT32 rate, UINT32 channels,
                            MediaSampleFormat format) {
    ComPtr<IMFMediaType> type;
    if (const auto hr = api.create_type(type.GetAddressOf()); FAILED(hr)) return hr;
    const bool floating = format == MediaSampleFormat::Float32;
    type->SetGUID(kMtMajorType, kMediaTypeAudio);
    type->SetGUID(kMtSubtype, floating ? kAudioFormatFloat : kAudioFormatPcm);
    type->SetUINT32(kMtAudioNumChannels, channels);
    type->SetUINT32(kMtAudioSamplesPerSecond, rate);
    type->SetUINT32(kMtAudioBitsPerSample, floating ? 32u : 16u);
    return reader.SetCurrentMediaType(kFirstAudioStream, nullptr, type.Get());
}

MediaSampleFormat current_format(IMFSourceReader& reader, UINT32 rate, UINT32 channels) {
    ComPtr<IMFMediaType> type;
    if (FAILED(reader.GetCurrentMediaType(kFirstAudioStream, type.GetAddressOf())))
        throw std::runtime_error("无法读取媒体解码输出格式");
    UINT32 actual_rate = rate;
    UINT32 actual_channels = channels;
    UINT32 bits = 0;
    GUID subtype{};
    type->GetUINT32(kMtAudioSamplesPerSecond, &actual_rate);
    type->GetUINT32(kMtAudioNumChannels, &actual_channels);
    type->GetUINT32(kMtAudioBitsPerSample, &bits);
    type->GetGUID(kMtSubtype, &subtype);
    if (actual_rate != rate || actual_channels != channels)
        throw std::runtime_error("媒体解码采样率或声道数与请求不符");
    if (bits == 32 && IsEqualGUID(subtype, kAudioFormatFloat)) return MediaSampleFormat::Float32;
    if (bits == 16 && IsEqualGUID(subtype, kAudioFormatPcm)) return MediaSampleFormat::Pcm16;
    throw std::runtime_error("媒体解码器返回了不支持的音频格式");
}

void append_sample(IMFSample& sample, MediaSampleFormat format, std::vector<float>& output) {
    ComPtr<IMFMediaBuffer> buffer;
    if (FAILED(sample.ConvertToContiguousBuffer(buffer.GetAddressOf())) || !buffer)
        throw std::runtime_error("无法读取媒体音频缓冲");
    BYTE* data = nullptr;
    DWORD bytes = 0;
    if (FAILED(buffer->Lock(&data, nullptr, &bytes)))
        throw std::runtime_error("无法锁定媒体音频缓冲");
    struct Unlock {
        IMFMediaBuffer& buffer;
        ~Unlock() { buffer.Unlock(); }
    } lock{*buffer.Get()};
    if (!bytes) return;
    const bool floating = format == MediaSampleFormat::Float32;
    const auto width = floating ? sizeof(float) : sizeof(std::int16_t);
    if (!data || bytes % width) throw std::runtime_error("媒体音频缓冲不完整");
    const auto size = output.size();
    output.resize(size + bytes / width);
    auto* samples = output.data() + size;
    if (floating) {
        std::memcpy(samples, data, bytes);
    } else {
        for (std::size_t i = 0; i < bytes / width; ++i) {
            std::int16_t value;
            std::memcpy(&value, data + i * width, width);
            samples[i] = value / 32768.0f;
        }
    }
}
} // namespace

bool media_foundation_available() {
    const ComApartment apartment;
    return media_api().error.empty();
}

DecodedMedia decode_media_foundation(const std::filesystem::path& path, const MediaDecodeOptions& options) {
    if (options.sample_rate < 0) throw std::invalid_argument("媒体解码采样率无效");
    const ComApartment apartment;
    if (FAILED(apartment.status) && apartment.status != RPC_E_CHANGED_MODE)
        throw std::runtime_error("无法初始化媒体解码所需的 COM");
    const auto& api = media_api();
    if (!api.error.empty()) throw std::runtime_error(api.error);

    ComPtr<IMFSourceReader> reader;
    const auto opened = api.create_reader(path.c_str(), nullptr, reader.GetAddressOf());
    if (FAILED(opened) || !reader) throw std::runtime_error("无法打开媒体文件（" + hresult_text(opened) + "）");
    ComPtr<IMFMediaType> native;
    if (FAILED(reader->GetNativeMediaType(kFirstAudioStream, 0, native.GetAddressOf())) || !native)
        throw std::runtime_error("媒体文件没有可解码的音频流");
    UINT32 source_rate = 0;
    UINT32 source_channels = 0;
    native->GetUINT32(kMtAudioSamplesPerSecond, &source_rate);
    native->GetUINT32(kMtAudioNumChannels, &source_channels);
    const auto rate = options.sample_rate ? static_cast<UINT32>(options.sample_rate) : source_rate;
    const auto channels = options.preserve_channels ? std::max(1u, source_channels) : 1u;
    if (!rate || !std::in_range<int>(rate) || !std::in_range<int>(channels) ||
        !std::in_range<int>(source_channels))
        throw std::runtime_error("媒体采样率或声道数无效");

    auto format = options.preferred_format;
    auto hr = request_output_type(api, *reader.Get(), rate, channels, format);
    if (FAILED(hr) && options.allow_format_fallback) {
        format = format == MediaSampleFormat::Float32 ? MediaSampleFormat::Pcm16 : MediaSampleFormat::Float32;
        hr = request_output_type(api, *reader.Get(), rate, channels, format);
    }
    if (FAILED(hr)) throw std::runtime_error("无法转换媒体音频（" + hresult_text(hr) + "）");
    auto output_format = current_format(*reader.Get(), rate, channels);
    UINT32 mask = 0;
    if (options.preserve_channels) native->GetUINT32(kMtAudioChannelMask, &mask);
    DecodedMedia result{static_cast<int>(rate), static_cast<int>(channels), static_cast<int>(source_channels),
                        mask, output_format, {}};
    for (;;) {
        DWORD flags = 0;
        ComPtr<IMFSample> sample;
        hr = reader->ReadSample(kFirstAudioStream, 0, nullptr, &flags, nullptr, sample.GetAddressOf());
        if (FAILED(hr) || (flags & MF_SOURCE_READERF_ERROR) != 0)
            throw std::runtime_error("读取媒体音频流失败（" + hresult_text(hr) + "）");
        if (flags & MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED)
            output_format = current_format(*reader.Get(), rate, channels);
        if (sample) append_sample(*sample.Get(), output_format, result.samples);
        if (flags & MF_SOURCE_READERF_ENDOFSTREAM) break;
    }
    if (result.samples.empty() || result.samples.size() % channels)
        throw std::runtime_error("媒体音频采样为空或不完整");
    return result;
}
} // namespace voc::audio
