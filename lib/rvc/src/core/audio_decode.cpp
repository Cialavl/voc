// ============================================================================
// rvc/core/audio_decode.cpp —— 推理输入多格式解码（WAV 原路径 + Media Foundation）
//
// WAV（.wav/.wave）：完全走 core::load_wav（数值/行为与以前逐位一致，不依赖 MF）。
// 非 WAV（mp3/flac/m4a/aac/wma 等）：Windows Media Foundation（MF）解码，**不新增链接依赖**：
//   * mfplat.dll（MFStartup/MFCreateMediaType）与 mfreadwrite.dll
//     （MFCreateSourceReaderFromURL）用 LoadLibraryW + GetProcAddress；
//   * IMFSourceReader/IMFMediaType/IMFSample/IMFMediaBuffer 只通过虚函数表调用（ComPtr 仅头文件）；
//   * MF 的 GUID 常量在 import lib 里是 extern 变量，这里本地 constexpr 定义同样的值；
//   * ole32 的 CoInitializeEx 也动态取（部分环境 MF 需要 COM 已初始化）。
//   （方案与 gsv_cpp/src/core/audio_decode.cpp 相同，已在其上验证；本文件不依赖 gsv_cpp。）
//
// 输出选择：非 WAV 优先请求 **PCM16** 输出，再按 value/32768 转 float32——这与 WAV 路径
// （PCM16 sample/32768.0）逐位同一口径，因此**无损格式（FLAC/ALAC）解码结果与等价 WAV 逐位一致**；
// 若编解码器不支持 PCM16 转换，则回退 MF 的 float32 输出（数值仍为同一 16-bit 网格的精确展开）。
// 多声道由 MF 的 Audio Converter 降混为单声道（输出类型固定 1 通道）。
// ============================================================================
#include "rvc/core/audio.hpp"

#include "rvc/core/utf8_path.hpp"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <mfapi.h>
#include <mfidl.h>
#include <mfreadwrite.h>
#include <wrl/client.h>
#endif

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <format>
#include <print>
#include <stdexcept>
#include <string>
#include <vector>

namespace rvc::core {
namespace {

#if defined(_WIN32)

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
constexpr DWORD kFirstAudioStream = static_cast<DWORD>(-3);  // MF_SOURCE_READER_FIRST_AUDIO_STREAM
constexpr DWORD kReaderFlagEndOfStream = 0x00000002;         // MF_SOURCE_READERF_ENDOFSTREAM
constexpr DWORD kReaderFlagCurrentTypeChanged = 0x00000001;  // MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED
constexpr DWORD kCoinitMultithreaded = 0x0;                  // COINIT_MULTITHREADED

std::string hresult_text(HRESULT hr) {
    return std::format("0x{:08X}", static_cast<unsigned long>(hr));
}

std::string upper_lower_extension(const std::filesystem::path& path) {
    const auto ext_u8 = path.extension().u8string();
    std::string ext(reinterpret_cast<const char*>(ext_u8.c_str()), ext_u8.size());
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return ext;
}

bool looks_like_riff_wave(const std::filesystem::path& path) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) {
        return false;
    }
    FILE* file = _wfopen(path.wstring().c_str(), L"rb");
    if (file == nullptr) {
        return false;
    }
    char header[12] = {0};
    const size_t read = std::fread(header, 1, sizeof(header), file);
    std::fclose(file);
    return read == sizeof(header) && std::memcmp(header, "RIFF", 4) == 0 &&
           std::memcmp(header + 8, "WAVE", 4) == 0;
}

// ---- Media Foundation 动态加载 ----
using MfStartupFn = HRESULT(WINAPI*)(ULONG, DWORD);
using MfShutdownFn = HRESULT(WINAPI*)();
using MfCreateSourceReaderFromUrlFn = HRESULT(WINAPI*)(LPCWSTR, IMFAttributes*, IMFSourceReader**);
using MfCreateMediaTypeFn = HRESULT(WINAPI*)(IMFMediaType**);
using CoInitializeExFn = HRESULT(WINAPI*)(LPVOID, DWORD);

struct MfApi {
    bool available = false;
    std::string error;
    MfStartupFn startup = nullptr;
    MfShutdownFn shutdown = nullptr;
    MfCreateSourceReaderFromUrlFn create_reader = nullptr;
    MfCreateMediaTypeFn create_media_type = nullptr;

    static const MfApi& instance() {
        static const MfApi api = [] {
            MfApi result;
            HMODULE mfplat = LoadLibraryW(L"mfplat.dll");
            HMODULE mfreadwrite = LoadLibraryW(L"mfreadwrite.dll");
            if (mfplat == nullptr || mfreadwrite == nullptr) {
                result.error = "系统缺少 Media Foundation 运行库（mfplat.dll / mfreadwrite.dll 加载失败；"
                               "Windows N 版需安装 Media Feature Pack）";
                return result;
            }
            result.startup = reinterpret_cast<MfStartupFn>(
                reinterpret_cast<void*>(GetProcAddress(mfplat, "MFStartup")));
            result.shutdown = reinterpret_cast<MfShutdownFn>(
                reinterpret_cast<void*>(GetProcAddress(mfplat, "MFShutdown")));
            result.create_media_type = reinterpret_cast<MfCreateMediaTypeFn>(
                reinterpret_cast<void*>(GetProcAddress(mfplat, "MFCreateMediaType")));
            result.create_reader = reinterpret_cast<MfCreateSourceReaderFromUrlFn>(
                reinterpret_cast<void*>(GetProcAddress(mfreadwrite, "MFCreateSourceReaderFromURL")));
            if (result.startup == nullptr || result.create_media_type == nullptr ||
                result.create_reader == nullptr) {
                result.error = "Media Foundation 导出函数缺失（mfplat.dll/mfreadwrite.dll 版本异常）";
                return result;
            }
            // 部分环境 MF 需要 COM 已初始化：动态调用 ole32!CoInitializeEx（失败可忽略）
            if (HMODULE ole32 = LoadLibraryW(L"ole32.dll"); ole32 != nullptr) {
                if (auto co_init = reinterpret_cast<CoInitializeExFn>(
                        reinterpret_cast<void*>(GetProcAddress(ole32, "CoInitializeEx")));
                    co_init != nullptr) {
                    (void)co_init(nullptr, kCoinitMultithreaded);  // RPC_E_CHANGED_MODE / S_FALSE 都可继续
                }
            }
            const HRESULT hr = result.startup(MF_VERSION, MFSTARTUP_LITE);
            if (FAILED(hr)) {
                result.error = "Media Foundation 初始化失败（MFStartup HRESULT " + hresult_text(hr) + "）";
                return result;
            }
            result.available = true;
            return result;
        }();
        return api;
    }
};

const MfApi& mf_api() { return MfApi::instance(); }

/// 请求输出类型：单声道、指定采样率、PCM16 或 float32（其余由 MF Audio Converter 转换）。
HRESULT request_output_type(IMFSourceReader* reader, UINT32 sample_rate, UINT32 channels, bool float_output) {
    const MfApi& api = mf_api();
    ComPtr<IMFMediaType> type;
    HRESULT hr = api.create_media_type(type.GetAddressOf());
    if (FAILED(hr) || !type) {
        return FAILED(hr) ? hr : E_OUTOFMEMORY;
    }
    type->SetGUID(kMtMajorType, kMediaTypeAudio);
    type->SetGUID(kMtSubtype, float_output ? kAudioFormatFloat : kAudioFormatPcm);
    type->SetUINT32(kMtAudioNumChannels, channels);
    type->SetUINT32(kMtAudioSamplesPerSecond, sample_rate);
    type->SetUINT32(kMtAudioBitsPerSample, float_output ? 32u : 16u);
    return reader->SetCurrentMediaType(kFirstAudioStream, nullptr, type.Get());
}

struct DecodedFrames {
    std::vector<float> mono;
    int sample_rate = 0;
    std::string container;  // 小写扩展名（无点）
    bool float_output = false;
    int source_channels = 0;
    int channels = 1;
};

DecodedFrames decode_with_media_foundation(const std::filesystem::path& path, bool preserve_channels) {
    const MfApi& api = mf_api();
    const std::string display(reinterpret_cast<const char*>(path.u8string().c_str()));
    if (!api.available) {
        throw std::runtime_error("非 WAV 输入解码不可用：" + api.error +
                                 "。建议：启用 Media Feature Pack，或用 ffmpeg 等工具先把文件转成 WAV：" +
                                 display);
    }
    ComPtr<IMFSourceReader> reader;
    HRESULT hr = api.create_reader(path.wstring().c_str(), nullptr, reader.GetAddressOf());
    if (FAILED(hr) || !reader) {
        throw std::runtime_error("无法打开音频文件（Media Foundation 不支持该容器/编码，或文件损坏）：" +
                                 display + "（MFCreateSourceReaderFromURL HRESULT " + hresult_text(hr) +
                                 "）。可先用 ffmpeg 等工具转成 WAV 再试");
    }
    ComPtr<IMFMediaType> native_type;
    hr = reader->GetNativeMediaType(kFirstAudioStream, 0, native_type.GetAddressOf());
    if (FAILED(hr) || !native_type) {
        throw std::runtime_error("文件中没有可解码的音频流（可能是纯视频/无音轨/格式异常）：" + display);
    }
    UINT32 native_rate = 0;
    UINT32 native_channels = 0;
    native_type->GetUINT32(kMtAudioSamplesPerSecond, &native_rate);
    native_type->GetUINT32(kMtAudioNumChannels, &native_channels);
    if (native_rate == 0) {
        throw std::runtime_error("无法读取音频采样率（格式异常）：" + display);
    }

    // 优先 PCM16（与 WAV 路径同口径，保证无损格式逐位一致）；不支持时回退 float32。
    const auto channels = preserve_channels ? std::max(1u, native_channels) : 1u;
    bool float_output = preserve_channels;
    hr = request_output_type(reader.Get(), native_rate, channels, float_output);
    if (FAILED(hr)) {
        float_output = !float_output;
        hr = request_output_type(reader.Get(), native_rate, channels, float_output);
        if (FAILED(hr)) {
            throw std::runtime_error("无法把音频解码为 PCM16/float32（编解码器不支持转换）：" + display +
                                     "（HRESULT " + hresult_text(hr) + "）");
        }
    }

    UINT32 out_rate = native_rate;
    UINT32 out_bits = float_output ? 32u : 16u;
    const auto validate_channels = [&](IMFMediaType& type) {
        UINT32 actual = channels;
        type.GetUINT32(kMtAudioNumChannels, &actual);
        if (actual != channels) throw std::runtime_error("解码声道数与请求不一致");
    };
    {
        ComPtr<IMFMediaType> current;
        if (SUCCEEDED(reader->GetCurrentMediaType(kFirstAudioStream, current.GetAddressOf())) && current) {
            validate_channels(*current.Get());
            current->GetUINT32(kMtAudioSamplesPerSecond, &out_rate);
            current->GetUINT32(kMtAudioBitsPerSample, &out_bits);
            GUID subtype{};
            if (SUCCEEDED(current->GetGUID(kMtSubtype, &subtype))) {
                float_output = IsEqualGUID(subtype, kAudioFormatFloat) != 0;
            }
        }
    }
    if (out_rate == 0) {
        out_rate = native_rate;
    }

    std::vector<float> mono;
    for (;;) {
        DWORD flags = 0;
        LONGLONG timestamp = 0;
        ComPtr<IMFSample> sample;
        hr = reader->ReadSample(kFirstAudioStream, 0, nullptr, &flags, &timestamp,
                                sample.GetAddressOf());
        if (FAILED(hr)) {
            throw std::runtime_error("读取音频流失败：" + display + "（ReadSample HRESULT " +
                                     hresult_text(hr) + "）");
        }
        if ((flags & kReaderFlagEndOfStream) != 0) {
            break;
        }
        if ((flags & kReaderFlagCurrentTypeChanged) != 0) {
            // 流中途类型变化（例如首帧后才确定），重新读输出类型继续。
            ComPtr<IMFMediaType> current;
            if (SUCCEEDED(reader->GetCurrentMediaType(kFirstAudioStream, current.GetAddressOf())) && current) {
                validate_channels(*current.Get());
                current->GetUINT32(kMtAudioSamplesPerSecond, &out_rate);
                current->GetUINT32(kMtAudioBitsPerSample, &out_bits);
                GUID subtype{};
                if (SUCCEEDED(current->GetGUID(kMtSubtype, &subtype))) {
                    float_output = IsEqualGUID(subtype, kAudioFormatFloat) != 0;
                }
            }
            continue;
        }
        if (!sample) {
            continue;
        }
        ComPtr<IMFMediaBuffer> buffer;
        if (FAILED(sample->ConvertToContiguousBuffer(buffer.GetAddressOf())) || !buffer) {
            continue;
        }
        BYTE* data = nullptr;
        DWORD length = 0;
        if (FAILED(buffer->Lock(&data, nullptr, &length))) {
            continue;
        }
        if (data != nullptr && length > 0) {
            if (float_output) {
                const std::size_t count = length / sizeof(float);
                const std::size_t old_size = mono.size();
                mono.resize(old_size + count);
                std::memcpy(mono.data() + old_size, data, count * sizeof(float));
            } else {
                const std::size_t count = length / sizeof(std::int16_t);
                const std::size_t old_size = mono.size();
                mono.resize(old_size + count);
                const auto* pcm = reinterpret_cast<const std::int16_t*>(data);
                for (std::size_t i = 0; i < count; ++i) {
                    mono[old_size + i] = static_cast<float>(pcm[i]) / 32768.0F;
                }
            }
        }
        buffer->Unlock();
    }

    if (mono.empty()) {
        throw std::runtime_error("解码结果为空（文件没有可用音频采样）：" + display);
    }
    DecodedFrames result;
    result.sample_rate = static_cast<int>(out_rate);
    result.mono = std::move(mono);
    result.container = upper_lower_extension(path);
    if (!result.container.empty() && result.container.front() == '.') {
        result.container.erase(result.container.begin());
    }
    result.float_output = float_output;
    result.source_channels = static_cast<int>(native_channels);
    result.channels = static_cast<int>(channels);
    std::println(stderr,
                 "[rvc] 音频解码：{}（{}，{} Hz，{:.2f} s，Media Foundation {}，源 {} 通道）", display,
                 result.container.empty() ? "non-wav" : result.container, result.sample_rate,
                 static_cast<double>(result.mono.size()) / (static_cast<double>(result.sample_rate) * channels),
                 float_output ? "float32" : "PCM16", result.source_channels);
    return result;
}

#endif  // _WIN32

}  // namespace

bool is_wav_input(const std::filesystem::path& path) {
    const auto ext_u8 = path.extension().u8string();
    std::string ext(reinterpret_cast<const char*>(ext_u8.c_str()), ext_u8.size());
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return ext == ".wav" || ext == ".wave";
}

bool media_foundation_available() {
#if defined(_WIN32)
    return mf_api().available;
#else
    return false;
#endif
}

static std::expected<Audio, std::string> load_audio_impl(const std::filesystem::path& path, bool preserve_channels) {
    const auto load_wave = preserve_channels ? load_wav_channels : load_wav;
    if (is_wav_input(path)) {
        // WAV 原路径：行为/数值完全不变（也不依赖 Media Foundation）。
        return load_wave(path);
    }
#if defined(_WIN32)
    try {
        const DecodedFrames decoded = decode_with_media_foundation(path, preserve_channels);
        Audio audio;
        audio.sample_rate = decoded.sample_rate;
        audio.samples = from_vector(decoded.mono);
        if (preserve_channels) {
            audio.samples = audio.samples.reshape({-1, decoded.channels}).transpose(0, 1);
        }
        return audio;
    } catch (const std::exception& mf_error) {
        // 扩展名不是 .wav、但内容其实是 RIFF/WAVE（用户误命名等）→ 回退 WAV 解码。
        if (looks_like_riff_wave(path)) {
            if (auto fallback = load_wave(path); fallback) {
                std::println(stderr,
                             "[rvc] 警告：文件扩展名不是 .wav 但内容是 RIFF/WAVE，已按 WAV 解码：{}",
                             reinterpret_cast<const char*>(path.u8string().c_str()));
                return fallback;
            }
        }
        return std::unexpected(std::string{"failed to decode audio: "} + mf_error.what());
    }
#else
    return std::unexpected(std::string{"non-WAV input decoding requires Windows Media Foundation: "} +
                           reinterpret_cast<const char*>(path.u8string().c_str()));
#endif
}

std::expected<Audio, std::string> load_audio(const std::filesystem::path& path) {
    return load_audio_impl(path, false);
}

std::expected<Audio, std::string> load_audio_channels(const std::filesystem::path& path) {
    return load_audio_impl(path, true);
}

}  // namespace rvc::core
