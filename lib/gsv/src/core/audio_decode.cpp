// ============================================================================
// gsv_cpp —— src/core/audio_decode.cpp
//
// WAV: 复用 core::read_wav；非 WAV: Windows Media Foundation 动态加载解码。
// 关键约束：**不新增链接依赖** ——
//   * mfplat.dll（MFStartup/MFCreateMediaType）与 mfreadwrite.dll
//     （MFCreateSourceReaderFromURL）用 LoadLibraryW + GetProcAddress；
//   * IMFSourceReader/IMFMediaType/IMFSample/IMFMediaBuffer 只通过虚函数表调用；
//   * MF 的 GUID 常量（MFMediaType_Audio 等）在 import lib 里是 extern 变量，这里本地
//     constexpr 定义同样的值（不引用 extern 符号），因此 gsv_core 不需要链 mfplat.lib；
//   * ole32 的 CoInitializeEx 也是动态取（部分环境 MF 需要 COM 已初始化）。
// ============================================================================
#include "core/audio_decode.hpp"

#include "core/log.hpp"
#include "core/paths.hpp"
#include "core/utf8.hpp"
#include "core/wav.hpp"
#include "media/av_audio.h"
#include <exception>
#include <optional>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#ifdef GSV_HAVE_SNDFILE
#include <sndfile.h>
#include <memory>
#include <optional>
#endif

#include <mfapi.h>
#include <mfidl.h>
#include <mfreadwrite.h>
#include <wrl/client.h>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace gsv::core {
namespace {

using Microsoft::WRL::ComPtr;

// ---- MF GUID / 常量（值为 Windows SDK mfapi.h/mfidl.h 中的同名常量；本地定义避免 extern 依赖）----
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

std::string lower_extension(const std::filesystem::path& path) {
    std::string ext = utf8::to_utf8(path.extension());
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return ext;
}

bool looks_like_riff_wave(const std::filesystem::path& path) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) {
        return false;
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return false;
    }
    char header[12] = {0};
    in.read(header, sizeof(header));
    return in.gcount() == static_cast<std::streamsize>(sizeof(header)) && std::memcmp(header, "RIFF", 4) == 0 &&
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
            if (result.startup == nullptr || result.create_media_type == nullptr || result.create_reader == nullptr) {
                result.error = "Media Foundation 导出函数缺失（mfplat.dll/mfreadwrite.dll 版本异常）";
                return result;
            }
            // 部分环境里 MF 需要 COM 已初始化：动态调用 ole32!CoInitializeEx（失败可忽略）
            if (HMODULE ole32 = LoadLibraryW(L"ole32.dll"); ole32 != nullptr) {
                if (auto co_init = reinterpret_cast<CoInitializeExFn>(
                        reinterpret_cast<void*>(GetProcAddress(ole32, "CoInitializeEx"))); co_init != nullptr) {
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

DecodedAudio decode_with_media_foundation(const std::filesystem::path& path, bool preserve_channels) {
    const MfApi& api = mf_api();
    const std::string display = utf8::to_utf8(path);
    if (!api.available) {
        throw std::runtime_error("非 WAV 参考音解码不可用：" + api.error + "。建议：启用 Media Feature Pack，"
                                 "或先把参考音转成 WAV（mp3/flac/m4a 等格式需要 Media Foundation）：" + display);
    }
    ComPtr<IMFSourceReader> reader;
    HRESULT hr = api.create_reader(path.wstring().c_str(), nullptr, reader.GetAddressOf());
    if (FAILED(hr) || !reader) {
        throw std::runtime_error("无法打开音频文件（Media Foundation 不支持该容器/编码，或文件损坏）：" + display +
                                 "（MFCreateSourceReaderFromURL HRESULT " + hresult_text(hr) +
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

    // 优先请求 float32；失败的编解码器/容器组合回退 PCM16（两者都由 MF 的转换器完成重采样/降混）
    const UINT32 channels = preserve_channels ? (std::max)(1u, native_channels) : 1u;
    bool float_output = true;
    hr = request_output_type(reader.Get(), native_rate, channels, /*float_output=*/true);
    if (FAILED(hr)) {
        float_output = false;
        hr = request_output_type(reader.Get(), native_rate, channels, /*float_output=*/false);
        if (FAILED(hr)) {
            throw std::runtime_error("无法把音频解码为 PCM/float（编解码器不支持转换）：" + display + "（HRESULT " +
                                     hresult_text(hr) + "）");
        }
    }

    UINT32 out_rate = native_rate;
    UINT32 out_bits = float_output ? 32u : 16u;
    {
        ComPtr<IMFMediaType> current;
        if (SUCCEEDED(reader->GetCurrentMediaType(kFirstAudioStream, current.GetAddressOf())) && current) {
            UINT32 current_channels = channels;
            current->GetUINT32(kMtAudioNumChannels, &current_channels);
            if (current_channels != channels) throw std::runtime_error("解码器通道数与请求不一致：" + display);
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
        hr = reader->ReadSample(kFirstAudioStream, 0, nullptr, &flags, &timestamp, sample.GetAddressOf());
        if (FAILED(hr)) {
            throw std::runtime_error("读取音频流失败：" + display + "（ReadSample HRESULT " + hresult_text(hr) + "）");
        }
        if ((flags & kReaderFlagEndOfStream) != 0) {
            break;
        }
        if ((flags & kReaderFlagCurrentTypeChanged) != 0) {
            ComPtr<IMFMediaType> current;
            if (SUCCEEDED(reader->GetCurrentMediaType(kFirstAudioStream, current.GetAddressOf())) && current) {
                UINT32 current_channels = channels;
                current->GetUINT32(kMtAudioNumChannels, &current_channels);
                if (current_channels != channels) throw std::runtime_error("音频流中途改变通道数：" + display);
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
    DecodedAudio result;
    result.sample_rate = static_cast<int>(out_rate);
    result.channels = static_cast<int>(channels);
    if (preserve_channels) {
        UINT32 mask = 0;
        constexpr GUID speaker_mask = {0x55fb5765,0x644a,0x4caf,{0x84,0x79,0x93,0x89,0x83,0xbb,0x15,0x88}};
        native_type->GetUINT32(speaker_mask, &mask);
        result.channel_mask = mask;
    }
    result.format = lower_extension(path);
    if (!result.format.empty() && result.format.front() == '.') {
        result.format.erase(result.format.begin());
    }
    result.samples = std::move(mono);
    log::info("音频解码: {}（{}，{} Hz，{:.2f} s，Media Foundation {}，源 {} 通道）", display, result.format,
              result.sample_rate, static_cast<double>(result.samples.size()) / (result.sample_rate * channels),
              float_output ? "float32" : "PCM16", native_channels);
    return result;
}

}  // namespace

bool is_wav_path(const std::filesystem::path& path) {
    const std::string ext = lower_extension(path);
    return ext == ".wav" || ext == ".wave";
}

bool media_foundation_available() { return mf_api().available; }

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
    using Library = std::unique_ptr<std::remove_pointer_t<HMODULE>, decltype(&FreeLibrary)>;
    const Library dll(LoadLibraryExW(L"sndfile.dll", nullptr, LOAD_LIBRARY_SEARCH_APPLICATION_DIR), FreeLibrary);
    if (!dll) return std::nullopt;
    const auto open = reinterpret_cast<decltype(&sf_wchar_open)>(GetProcAddress(dll.get(), "sf_wchar_open"));
    const auto read = reinterpret_cast<decltype(&sf_readf_float)>(GetProcAddress(dll.get(), "sf_readf_float"));
    const auto close = reinterpret_cast<decltype(&sf_close)>(GetProcAddress(dll.get(), "sf_close"));
    const auto error = reinterpret_cast<decltype(&sf_error)>(GetProcAddress(dll.get(), "sf_error"));
    if (!open || !read || !close || !error) return std::nullopt;
    SF_INFO info{};
    const std::unique_ptr<SNDFILE, decltype(close)> file(open(path.c_str(), SFM_READ, &info), close);
    if (!file || (info.format & SF_FORMAT_TYPEMASK) != expected_format) return std::nullopt;
    const std::string format = expected_format == SF_FORMAT_MPEG ? "mp3" : "ogg";
    if (info.samplerate <= 0 || info.channels < 1 || info.channels > 256)
        throw std::runtime_error("无效的音频采样率或声道数：" + utf8::to_utf8(path));
    constexpr sf_count_t block = 4096;
    std::vector<float> buffer(block * info.channels);
    WavAudio audio;
    audio.sample_rate = info.samplerate;
    audio.channels = info.channels;
    for (sf_count_t frames; (frames = read(file.get(), buffer.data(), block)) > 0;)
        audio.samples.insert(audio.samples.end(), buffer.begin(), buffer.begin() + frames * info.channels);
    if (error(file.get()) || audio.samples.empty()) throw std::runtime_error("音频解码失败：" + utf8::to_utf8(path));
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
        return decode_with_media_foundation(path, preserve_channels);
    } catch (const std::exception& mf_error) {
        // 扩展名不是 wav、但内容其实是 RIFF/WAVE（用户误命名等）→ 回退 WAV 解码（warn）
        if (looks_like_riff_wave(path)) {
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
