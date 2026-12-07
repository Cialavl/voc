// ============================================================================
// rvc/io/audio_encoder.cpp —— 输出音频格式（WAV 16/24/32f + MF FLAC/MP3/M4A）
//
// WAV：纯 C++ 写出。16-bit 量化完全复用 core::save_wav_pcm16 的口径
// （peak/0.99 缩放 + 向零截断，官方 pipeline.py:402-406）；24-bit 同口径 ×2^23；
// 32-bit float 写原始 float32（不再缩放，避免精度损失）。
//
// FLAC/MP3/M4A：Windows Media Foundation SinkWriter 转码，**不新增链接依赖**：
//   * mfplat.dll（MFStartup/MFCreateMediaType/MFCreateSample/MFCreateMemoryBuffer）、
//     mfreadwrite.dll（MFCreateSinkWriterFromURL）用 LoadLibraryW + GetProcAddress；
//   * IMFMediaType/IMFSinkWriter/IMFSample/IMFMediaBuffer 只走虚表（ComPtr 仅头文件）；
//   * GUID 本地 constexpr 定义（同 SDK 值），ole32!CoInitializeEx 动态调用。
// 变声编码默认使用 PCM16；分离工具还使用原生 PCM24 FLAC。
// MP3/M4A 有损（默认 192 kbps，可用 bitrate_kbps 调整）。
// 方案与 core/audio_decode.cpp（task-24 的 MF 解码）相同。
// ============================================================================
#include "rvc/io/audio_encoder.hpp"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <mfapi.h>
#include <mfidl.h>
#include <mferror.h>
#include <mfobjects.h>
#include <mfreadwrite.h>
#include <mftransform.h>
#include <wrl/client.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace rvc::io {
namespace {

// ============================================================================
// 工具与 PCM16 量化（与 core/audio.cpp::pcm16_quantize_like_python 完全一致）
// ============================================================================

std::vector<float> flatten_samples(const torch::Tensor& samples) {
    const auto cpu = samples.detach().to(torch::kCPU).to(torch::kFloat32).contiguous();
    const auto* data = cpu.data_ptr<float>();
    return std::vector<float>(data, data + cpu.numel());
}

/// 官方 pipeline.py:402-406：audio_max=max(|x|)/0.99；>1 时 max_int16/=audio_max；
/// 再 (x*max_int16) 向零截断成 int16（与 core::save_wav_pcm16 逐位一致）。
std::vector<int16_t> quantize_pcm16(const std::vector<float>& samples) {
    std::vector<int16_t> pcm(samples.size(), 0);
    if (samples.empty()) {
        return pcm;
    }
    double peak = 0.0;
    for (const float value : samples) {
        const double magnitude = std::fabs(static_cast<double>(value));
        if (magnitude > peak) {
            peak = magnitude;
        }
    }
    const double audio_max = peak / 0.99;
    double max_int16 = 32768.0;
    if (audio_max > 1.0) {
        max_int16 /= audio_max;
    }
    for (size_t i = 0; i < samples.size(); ++i) {
        const double scaled = static_cast<double>(samples[i]) * max_int16;
        if (std::isfinite(scaled)) {
            pcm[i] = static_cast<int16_t>(std::clamp(scaled, -32768.0, 32767.0));
        }
    }
    return pcm;
}

/// 24-bit PCM：与 16-bit 同口径（peak/0.99 缩放 + 向零截断），max = 2^23。
std::vector<int32_t> quantize_pcm24(const std::vector<float>& samples) {
    std::vector<int32_t> pcm(samples.size(), 0);
    if (samples.empty()) {
        return pcm;
    }
    double peak = 0.0;
    for (const float value : samples) {
        const double magnitude = std::fabs(static_cast<double>(value));
        if (magnitude > peak) {
            peak = magnitude;
        }
    }
    const double audio_max = peak / 0.99;
    double max_int24 = 8388608.0;
    if (audio_max > 1.0) {
        max_int24 /= audio_max;
    }
    for (size_t i = 0; i < samples.size(); ++i) {
        const double scaled = static_cast<double>(samples[i]) * max_int24;
        if (std::isfinite(scaled)) {
            pcm[i] = static_cast<int32_t>(std::clamp(scaled, -8388608.0, 8388607.0));
        }
    }
    return pcm;
}

// ============================================================================
// WAV 写出（16/24/32f）
// ============================================================================

class WavStream {
 public:
    explicit WavStream(const std::filesystem::path& path) : stream_(path, std::ios::binary) {}
    bool ok() const { return static_cast<bool>(stream_); }
    void u16(uint16_t value) { stream_.write(reinterpret_cast<const char*>(&value), 2); }
    void u32(uint32_t value) { stream_.write(reinterpret_cast<const char*>(&value), 4); }
    void raw(const void* data, size_t bytes) {
        stream_.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    }
    bool finish() {
        stream_.flush();
        return ok();
    }

 private:
    std::ofstream stream_;
};

std::expected<void, std::string> write_wav(const std::filesystem::path& path,
                                           const std::vector<float>& samples, int sample_rate,
                                           int bits, int channels = 1, bool normalize = true) {
    if (sample_rate <= 0 || (channels != 1 && channels != 2) || samples.size() % channels != 0) {
        return std::unexpected("WAV 采样率或声道数无效");
    }
    if (bits != 16 && bits != 24 && bits != 32) {
        return std::unexpected("WAV 位深需要 16、24 或 32");
    }
    if (samples.size() > (std::numeric_limits<std::uint32_t>::max() - 37ULL) / (bits / 8)) {
        return std::unexpected("WAV 超出 RIFF 大小限制");
    }
    WavStream out(path);
    if (!out.ok()) {
        return std::unexpected("无法写输出 WAV：" + path.string());
    }
    const bool is_float = bits == 32;
    const int bytes_per_sample = bits / 8;
    const uint32_t data_bytes =
        static_cast<uint32_t>(samples.size() * static_cast<size_t>(bytes_per_sample));
    out.raw("RIFF", 4);
    out.u32(36 + data_bytes + (data_bytes & 1U));
    out.raw("WAVE", 4);
    out.raw("fmt ", 4);
    out.u32(16);
    out.u16(is_float ? 3 : 1);
    out.u16(static_cast<uint16_t>(channels));
    out.u32(static_cast<uint32_t>(sample_rate));
    out.u32(static_cast<uint32_t>(sample_rate) * static_cast<uint32_t>(bytes_per_sample * channels));
    out.u16(static_cast<uint16_t>(bytes_per_sample * channels));
    out.u16(static_cast<uint16_t>(bits));
    out.raw("data", 4);
    out.u32(data_bytes);
    if (is_float) {
        out.raw(samples.data(), samples.size() * sizeof(float));
    } else if (bits == 16) {
        auto pcm = normalize ? quantize_pcm16(samples) : std::vector<int16_t>{};
        if (!normalize) {
            pcm.reserve(samples.size());
            for (const float sample : samples) {
                pcm.push_back(static_cast<int16_t>(std::clamp(std::floor(sample * 32768.0), -32768.0, 32767.0)));
            }
        }
        out.raw(pcm.data(), pcm.size() * sizeof(int16_t));
    } else {
        auto pcm = normalize ? quantize_pcm24(samples) : std::vector<int32_t>{};
        if (!normalize) {
            pcm.reserve(samples.size());
            for (const float sample : samples) {
                pcm.push_back(static_cast<int32_t>(std::clamp(std::floor(sample * 8388608.0), -8388608.0, 8388607.0)));
            }
        }
        std::vector<char> packed(static_cast<size_t>(pcm.size()) * 3);
        for (size_t i = 0; i < pcm.size(); ++i) {
            const uint32_t value = static_cast<uint32_t>(pcm[i]);
            packed[i * 3 + 0] = static_cast<char>(value & 0xFF);
            packed[i * 3 + 1] = static_cast<char>((value >> 8) & 0xFF);
            packed[i * 3 + 2] = static_cast<char>((value >> 16) & 0xFF);
        }
        out.raw(packed.data(), packed.size());
    }
    if (data_bytes & 1U) {
        constexpr char padding = 0;
        out.raw(&padding, 1);
    }
    if (!out.finish()) return std::unexpected("WAV 写入失败");
    return {};
}

#if defined(_WIN32)
// ============================================================================
// Media Foundation 动态加载（与 core/audio_decode.cpp 同方案）
// ============================================================================

using Microsoft::WRL::ComPtr;

constexpr GUID kMtMajorType = {0x48eba18e, 0xf8c9, 0x4687, {0xbf, 0x11, 0x0a, 0x74, 0xc9, 0xf9, 0x6a, 0x8f}};
constexpr GUID kMtSubtype = {0xf7e34c9a, 0x42e8, 0x4714, {0xb7, 0x4b, 0xcb, 0x29, 0xd7, 0x2c, 0x35, 0xe5}};
constexpr GUID kMtAudioNumChannels = {0x37e48bf5, 0x645e, 0x4c5b, {0x89, 0xde, 0xad, 0xa9, 0xe2, 0x9b, 0x69, 0x6a}};
constexpr GUID kMtAudioSamplesPerSecond = {0x5faeeae7, 0x0290, 0x4c31, {0x9e, 0x8a, 0xc5, 0x34, 0xf6, 0x8d, 0x9d, 0xba}};
constexpr GUID kMtAudioBitsPerSample = {0xf2deb57f, 0x40fa, 0x4764, {0xaa, 0x33, 0xed, 0x4f, 0x2d, 0x1f, 0xf6, 0x69}};
constexpr GUID kMtAudioBlockAlignment = {0x322de230, 0x9eeb, 0x43bd, {0xab, 0x7a, 0xff, 0x41, 0x22, 0x51, 0x54, 0x1d}};
constexpr GUID kMtAudioAvgBytesPerSecond = {0x1aab75c8, 0xcfef, 0x451c, {0xab, 0x95, 0xac, 0x03, 0x4b, 0x8e, 0x17, 0x31}};
constexpr GUID kMtAacPayloadType = {0xbfbabe79, 0x7434, 0x4d1c, {0x94, 0xf0, 0x72, 0xa3, 0xb9, 0xe1, 0x71, 0x88}};
constexpr GUID kMtAacProfileLevel = {0x7632f0e6, 0x9538, 0x4d61, {0xac, 0xda, 0xea, 0x29, 0xc8, 0xc1, 0x44, 0x56}};
constexpr GUID kMediaTypeAudio = {0x73647561, 0x0000, 0x0010, {0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71}};
constexpr GUID kAudioFormatPcm = {0x00000001, 0x0000, 0x0010, {0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71}};
constexpr GUID kAudioFormatFloat = {0x00000003, 0x0000, 0x0010, {0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71}};
constexpr GUID kAudioFormatMp3 = {0x00000055, 0x0000, 0x0010, {0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71}};
constexpr GUID kAudioFormatAac = {0x00001610, 0x0000, 0x0010, {0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71}};
constexpr GUID kAudioFormatFlac = {0x0000f1ac, 0x0000, 0x0010, {0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71}};
constexpr GUID kMftCategoryAudioEncoder = {0x91c64bd0, 0xf91e, 0x4d8c, {0x92, 0x76, 0xdb, 0x24, 0x82, 0x79, 0xd9, 0x75}};
constexpr DWORD kCoinitMultithreaded = 0x0;

std::string hresult_text(HRESULT hr) {
    return std::format("0x{:08X}", static_cast<unsigned long>(hr));
}

using MfStartupFn = HRESULT(WINAPI*)(ULONG, DWORD);
using MfShutdownFn = HRESULT(WINAPI*)();
using MfCreateMediaTypeFn = HRESULT(WINAPI*)(IMFMediaType**);
using MfCreateSinkWriterFromUrlFn = HRESULT(WINAPI*)(LPCWSTR, IMFByteStream*, IMFAttributes*,
                                                   IMFSinkWriter**);
using MfCreateSampleFn = HRESULT(WINAPI*)(IMFSample**);
using MfCreateMemoryBufferFn = HRESULT(WINAPI*)(DWORD, IMFMediaBuffer**);
using CoInitializeExFn = HRESULT(WINAPI*)(LPVOID, DWORD);
using MfEnumExFn = HRESULT(WINAPI*)(GUID, UINT32, const MFT_REGISTER_TYPE_INFO*,
                                    const MFT_REGISTER_TYPE_INFO*, IMFActivate***, UINT32*);
using CoTaskMemFreeFn = void(WINAPI*)(LPVOID);

struct MfApi {
    bool available = false;
    std::string error;
    MfStartupFn startup = nullptr;
    MfShutdownFn shutdown = nullptr;
    MfCreateMediaTypeFn create_media_type = nullptr;
    MfCreateSinkWriterFromUrlFn create_sink_writer = nullptr;
    MfCreateSampleFn create_sample = nullptr;
    MfCreateMemoryBufferFn create_memory_buffer = nullptr;
    MfEnumExFn enumerate = nullptr;
    CoTaskMemFreeFn co_task_mem_free = nullptr;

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
            result.create_sample = reinterpret_cast<MfCreateSampleFn>(
                reinterpret_cast<void*>(GetProcAddress(mfplat, "MFCreateSample")));
            result.create_memory_buffer = reinterpret_cast<MfCreateMemoryBufferFn>(
                reinterpret_cast<void*>(GetProcAddress(mfplat, "MFCreateMemoryBuffer")));
            result.enumerate = reinterpret_cast<MfEnumExFn>(
                reinterpret_cast<void*>(GetProcAddress(mfplat, "MFTEnumEx")));
            result.create_sink_writer = reinterpret_cast<MfCreateSinkWriterFromUrlFn>(
                reinterpret_cast<void*>(GetProcAddress(mfreadwrite, "MFCreateSinkWriterFromURL")));
            if (result.startup == nullptr || result.create_media_type == nullptr ||
                result.create_sink_writer == nullptr || result.create_sample == nullptr ||
                result.create_memory_buffer == nullptr) {
                result.error = "Media Foundation 导出函数缺失（mfplat.dll/mfreadwrite.dll 版本异常）";
                return result;
            }
            if (HMODULE ole32 = LoadLibraryW(L"ole32.dll"); ole32 != nullptr) {
                if (auto co_init = reinterpret_cast<CoInitializeExFn>(
                        reinterpret_cast<void*>(GetProcAddress(ole32, "CoInitializeEx")));
                    co_init != nullptr) {
                    (void)co_init(nullptr, kCoinitMultithreaded);
                }
                result.co_task_mem_free = reinterpret_cast<CoTaskMemFreeFn>(
                    reinterpret_cast<void*>(GetProcAddress(ole32, "CoTaskMemFree")));
            }
            const HRESULT hr = result.startup(MF_VERSION, MFSTARTUP_LITE);
            if (FAILED(hr)) {
                result.error =
                    "Media Foundation 初始化失败（MFStartup HRESULT " + hresult_text(hr) + "）";
                return result;
            }
            result.available = true;
            return result;
        }();
        return api;
    }
};

HRESULT make_audio_type(const MfApi& api, ComPtr<IMFMediaType>& type, const GUID& subtype,
                        int sample_rate, int bits, int channels, int avg_bytes_per_second,
                        int block_alignment) {
    HRESULT hr = api.create_media_type(type.GetAddressOf());
    if (FAILED(hr) || !type) {
        return FAILED(hr) ? hr : E_OUTOFMEMORY;
    }
    type->SetGUID(kMtMajorType, kMediaTypeAudio);
    type->SetGUID(kMtSubtype, subtype);
    type->SetUINT32(kMtAudioNumChannels, static_cast<UINT32>(channels));
    type->SetUINT32(kMtAudioSamplesPerSecond, static_cast<UINT32>(sample_rate));
    type->SetUINT32(kMtAudioBitsPerSample, static_cast<UINT32>(bits));
    if (avg_bytes_per_second > 0) {
        type->SetUINT32(kMtAudioAvgBytesPerSecond, static_cast<UINT32>(avg_bytes_per_second));
    }
    if (block_alignment > 0) {
        type->SetUINT32(kMtAudioBlockAlignment, static_cast<UINT32>(block_alignment));
    }
    return S_OK;
}

struct SinkStream {
    ComPtr<IMFSinkWriter> writer;
    DWORD stream_index = 0;
};

/// 构造输出（编码器）media type。variant 从「完整」到「最简」：
/// 不同 Windows 版本的 MP3/AAC/FLAC 编码器对 bits/avg/block/AAC 属性要求不同，
/// SinkWriter 在 SetInputMediaType 阶段可能返回 0xC00D36B4（MF_E_INVALIDMEDIATYPE），
/// 因此按组合尝试（实测 task-33：FLAC 需要完整属性；MP3/AAC 部分系统需要宽松变体）。
HRESULT make_output_type(const MfApi& api, AudioFormat format, int sample_rate, int channels,
                         int bitrate_kbps, int variant, ComPtr<IMFMediaType>& output_type, int bits = 16) {
    HRESULT hr = api.create_media_type(output_type.GetAddressOf());
    if (FAILED(hr) || !output_type) {
        return FAILED(hr) ? hr : E_OUTOFMEMORY;
    }
    const GUID* subtype = &kAudioFormatFlac;
    if (format == AudioFormat::Mp3) {
        subtype = &kAudioFormatMp3;
    } else if (format == AudioFormat::M4a) {
        subtype = &kAudioFormatAac;
    }
    output_type->SetGUID(kMtMajorType, kMediaTypeAudio);
    output_type->SetGUID(kMtSubtype, *subtype);
    output_type->SetUINT32(kMtAudioNumChannels, static_cast<UINT32>(channels));
    output_type->SetUINT32(kMtAudioSamplesPerSecond, static_cast<UINT32>(sample_rate));
    const bool with_bits = variant <= 3;
    const bool with_avg = variant <= 2;
    const bool with_block = variant <= 1;
    if (with_bits) {
        output_type->SetUINT32(kMtAudioBitsPerSample, bits);
    }
    if (with_avg) {
        output_type->SetUINT32(kMtAudioAvgBytesPerSecond,
                               static_cast<UINT32>(std::max(8, bitrate_kbps * 1000 / 8)));
    }
    if (with_block) {
        output_type->SetUINT32(kMtAudioBlockAlignment, 1);
    }
    if (format == AudioFormat::M4a) {
        if (variant <= 1) {
            output_type->SetUINT32(kMtAacPayloadType, variant == 0 ? 1 : 0);
        }
        if (variant <= 2) {
            output_type->SetUINT32(kMtAacProfileLevel, 0x29);
        }
    }
    return S_OK;
}

/// 构造输入（PCM16 或 float32）media type；variant 同上，从完整到最简。
HRESULT make_input_type(const MfApi& api, int sample_rate, int channels, int variant,
                        ComPtr<IMFMediaType>& input_type, int bits = 16) {
    HRESULT hr = api.create_media_type(input_type.GetAddressOf());
    if (FAILED(hr) || !input_type) {
        return FAILED(hr) ? hr : E_OUTOFMEMORY;
    }
    const bool float_input = variant == 3;
    const int input_bits = float_input ? 32 : bits;
    input_type->SetGUID(kMtMajorType, kMediaTypeAudio);
    input_type->SetGUID(kMtSubtype, float_input ? kAudioFormatFloat : kAudioFormatPcm);
    input_type->SetUINT32(kMtAudioNumChannels, static_cast<UINT32>(channels));
    input_type->SetUINT32(kMtAudioSamplesPerSecond, static_cast<UINT32>(sample_rate));
    if (variant != 4) {
        input_type->SetUINT32(kMtAudioBitsPerSample, input_bits);
    }
    if (variant == 0 || variant == 3) {
        input_type->SetUINT32(kMtAudioBlockAlignment, channels * (input_bits / 8));
        input_type->SetUINT32(kMtAudioAvgBytesPerSecond,
                              static_cast<UINT32>(sample_rate * channels * (input_bits / 8)));
    } else if (variant == 1) {
        input_type->SetUINT32(kMtAudioBlockAlignment, channels * (input_bits / 8));
    }
    return S_OK;
}

std::expected<SinkStream, std::string> open_sink_writer(const std::filesystem::path& path,
                                                        AudioFormat format, int sample_rate, int channels,
                                                        int bitrate_kbps, int bits = 16) {
    const MfApi& api = MfApi::instance();
    if (!api.available) {
        return std::unexpected(api.error + "（--format flac/mp3/m4a 需要 Media Foundation 编码器；"
                                              "可改用 --format wav 后用 ffmpeg/PyAV 转码）");
    }
    const std::string display(reinterpret_cast<const char*>(path.u8string().c_str()));
    std::string last_error;
    // 输出/输入 media type 组合（顺序：先完整属性，再逐步放宽）。
    std::vector<int> output_variants;
    std::vector<int> input_variants;
    if (format == AudioFormat::Mp3) {
        output_variants = {0, 1, 2, 3};
        input_variants = {0, 1, 2, 3, 4};
    } else if (format == AudioFormat::M4a) {
        output_variants = {0, 1, 2, 3, 4};
        input_variants = {0, 1, 4};
    } else {
        output_variants = {0, 1, 2};
        input_variants = bits == 24 ? std::vector<int>{0, 1} : std::vector<int>{0, 1, 4};
    }
    for (const int out_variant : output_variants) {
        for (const int in_variant : input_variants) {
            std::error_code ec;
            std::filesystem::remove(path, ec);
            SinkStream sink;
            HRESULT hr = api.create_sink_writer(path.wstring().c_str(), nullptr, nullptr,
                                                sink.writer.GetAddressOf());
            if (FAILED(hr) || !sink.writer) {
                last_error = "MFCreateSinkWriterFromURL HRESULT " + hresult_text(hr);
                continue;
            }
            ComPtr<IMFMediaType> output_type;
            hr = make_output_type(api, format, sample_rate, channels, bitrate_kbps, out_variant,
                                  output_type, bits);
            if (FAILED(hr) || !output_type) {
                last_error = "创建输出 media type 失败 HRESULT " + hresult_text(hr);
                continue;
            }
            hr = sink.writer->AddStream(output_type.Get(), &sink.stream_index);
            if (FAILED(hr)) {
                last_error = "AddStream(out=" + std::to_string(out_variant) + ") HRESULT " +
                             hresult_text(hr);
                continue;
            }
            ComPtr<IMFMediaType> input_type;
            hr = make_input_type(api, sample_rate, channels, in_variant, input_type, bits);
            if (FAILED(hr) || !input_type) {
                last_error = "创建输入 media type 失败 HRESULT " + hresult_text(hr);
                continue;
            }
            hr = sink.writer->SetInputMediaType(sink.stream_index, input_type.Get(), nullptr);
            if (FAILED(hr)) {
                last_error = "SetInputMediaType(in=" + std::to_string(in_variant) +
                             ") HRESULT " + hresult_text(hr);
                continue;
            }
            hr = sink.writer->BeginWriting();
            if (FAILED(hr)) {
                last_error = "BeginWriting(out=" + std::to_string(out_variant) +
                             ",in=" + std::to_string(in_variant) + ") HRESULT " +
                             hresult_text(hr);
                continue;
            }
            return sink;
        }
    }
    std::string format_name = format == AudioFormat::Mp3
                                  ? "mp3"
                                  : (format == AudioFormat::M4a ? "m4a(AAC)" : "flac");
    return std::unexpected("SinkWriter 无法接受 " + format_name + " 输出/输入类型：" + display +
                           "（最后一次失败：" + last_error +
                           "）。系统 MF 缺少该编码器/容器时请用 --format wav + ffmpeg/PyAV 转码");
}

std::expected<void, std::string> write_pcm_to_sink(SinkStream& sink,
    std::span<const std::byte> pcm, int sample_rate, int frame_bytes) {
    const MfApi& api = MfApi::instance();
    const size_t chunk_bytes = static_cast<size_t>(sample_rate) * frame_bytes;
    LONGLONG timestamp = 0;
    for (size_t offset = 0; offset < pcm.size(); offset += chunk_bytes) {
        const DWORD bytes = static_cast<DWORD>(std::min(chunk_bytes, pcm.size() - offset));
        ComPtr<IMFMediaBuffer> buffer;
        HRESULT hr = api.create_memory_buffer(bytes, buffer.GetAddressOf());
        if (FAILED(hr) || !buffer) {
            return std::unexpected("MFCreateMemoryBuffer 失败 HRESULT " + hresult_text(hr));
        }
        BYTE* data = nullptr;
        DWORD max_length = 0;
        hr = buffer->Lock(&data, &max_length, nullptr);
        if (FAILED(hr) || data == nullptr) {
            return std::unexpected("IMFMediaBuffer::Lock 失败 HRESULT " + hresult_text(hr));
        }
        std::memcpy(data, pcm.data() + offset, bytes);
        buffer->Unlock();
        buffer->SetCurrentLength(bytes);
        ComPtr<IMFSample> sample;
        hr = api.create_sample(sample.GetAddressOf());
        if (FAILED(hr) || !sample) {
            return std::unexpected("MFCreateSample 失败 HRESULT " + hresult_text(hr));
        }
        sample->AddBuffer(buffer.Get());
        const LONGLONG duration =
            static_cast<LONGLONG>(10'000'000.0 * static_cast<double>(bytes / frame_bytes) / sample_rate);
        sample->SetSampleTime(timestamp);
        sample->SetSampleDuration(duration);
        hr = sink.writer->WriteSample(sink.stream_index, sample.Get());
        if (FAILED(hr)) {
            return std::unexpected("IMFSinkWriter::WriteSample 失败 HRESULT " + hresult_text(hr));
        }
        timestamp += duration;
    }
    return {};
}

/// MP3：本机 MF 的 MP3 容器 SinkWriter 拒绝 PCM 输入（0xC00D36B4 MF_E_INVALIDMEDIATYPE，
/// 多组 media type 变体均失败），但 MP3 编码器 MFT 存在；MP3 文件本身就是 MPEG-1/2 Layer III
/// 帧序列（无需容器），这里直接驱动编码器 MFT 并把输出帧顺序写入文件。
std::string describe_encoder_types(IMFTransform* encoder) {
    std::string detail;
    const auto guid_text = [](const GUID& guid) {
        return std::format("{{{:08X}-{:04X}-{:04X}-...}}", guid.Data1, guid.Data2, guid.Data3);
    };
    const auto describe = [&](bool output, const ComPtr<IMFMediaType>& type) {
        if (!type) return std::string("null");
        GUID subtype{};
        type->GetGUID(kMtSubtype, &subtype);
        UINT32 channels = 0, sr = 0, bits = 0;
        type->GetUINT32(kMtAudioNumChannels, &channels);
        type->GetUINT32(kMtAudioSamplesPerSecond, &sr);
        type->GetUINT32(kMtAudioBitsPerSample, &bits);
        return std::format("{}{} ch={} sr={} bits={}", output ? "out" : "in",
                           guid_text(subtype), channels, sr, bits);
    };
    for (DWORD i = 0; i < 8; ++i) {
        ComPtr<IMFMediaType> type;
        if (FAILED(encoder->GetInputAvailableType(0, i, type.GetAddressOf())) || !type) break;
        detail += (detail.empty() ? "" : "; ") + describe(false, type);
    }
    for (DWORD i = 0; i < 8; ++i) {
        ComPtr<IMFMediaType> type;
        if (FAILED(encoder->GetOutputAvailableType(0, i, type.GetAddressOf())) || !type) break;
        detail += (detail.empty() ? "" : "; ") + describe(true, type);
    }
    return detail.empty() ? "(无可用类型)" : detail;
}
std::expected<void, std::string> encode_mp3_with_mft(const std::filesystem::path& path,
                                                    std::span<const int16_t> pcm,
                                                    int sample_rate, int source_channels, int bitrate_kbps) {
    const MfApi& api = MfApi::instance();
    if (!api.available) {
        return std::unexpected(api.error);
    }
    if (api.enumerate == nullptr || api.co_task_mem_free == nullptr) {
        return std::unexpected("Media Foundation 缺少 MFTEnumEx/CoTaskMemFree 导出，无法直接驱动 MP3 编码器");
    }
    MFT_REGISTER_TYPE_INFO input_info{kMediaTypeAudio, kAudioFormatPcm};
    MFT_REGISTER_TYPE_INFO output_info{kMediaTypeAudio, kAudioFormatMp3};
    IMFActivate** activates = nullptr;
    UINT32 count = 0;
    HRESULT hr = api.enumerate(kMftCategoryAudioEncoder, 0x3F | 0x40, &input_info, &output_info,
                               &activates, &count);
    if (FAILED(hr)) {
        return std::unexpected("枚举 MF MP3 编码器失败 HRESULT " + hresult_text(hr));
    }
    if (count == 0 || activates == nullptr) {
        if (activates != nullptr) {
            api.co_task_mem_free(activates);
        }
        return std::unexpected("系统未注册 MP3 编码器 MFT（--format mp3 不可用；请用 WAV + ffmpeg/PyAV 转码）");
    }
    ComPtr<IMFActivate> activate;
    activate.Attach(activates[0]);
    for (UINT32 i = 1; i < count; ++i) {
        if (activates[i] != nullptr) {
            activates[i]->Release();
        }
    }
    api.co_task_mem_free(activates);
    ComPtr<IMFTransform> encoder;
    hr = activate->ActivateObject(__uuidof(IMFTransform),
                                  reinterpret_cast<void**>(encoder.GetAddressOf()));
    if (FAILED(hr) || !encoder) {
        return std::unexpected("激活 MP3 编码器 MFT 失败 HRESULT " + hresult_text(hr));
    }

    const auto make_type = [&](const GUID& subtype, int variant, bool is_output, int channels,
                               ComPtr<IMFMediaType>& type) -> HRESULT {
        HRESULT result = api.create_media_type(type.GetAddressOf());
        if (FAILED(result) || !type) {
            return FAILED(result) ? result : E_OUTOFMEMORY;
        }
        type->SetGUID(kMtMajorType, kMediaTypeAudio);
        type->SetGUID(kMtSubtype, subtype);
        type->SetUINT32(kMtAudioNumChannels, static_cast<UINT32>(channels));
        type->SetUINT32(kMtAudioSamplesPerSecond, static_cast<UINT32>(sample_rate));
        const bool with_bits = variant == 0 || variant == 1 || variant == 2;
        const bool with_avg = variant == 0 || variant == 1 || variant == 4 || variant == 5;
        const bool with_block = variant == 0 || variant == 4;
        if (with_bits) {
            type->SetUINT32(kMtAudioBitsPerSample, 16);
        }
        if (with_block) {
            type->SetUINT32(kMtAudioBlockAlignment, is_output ? 1 : channels * 2);
        }
        if (with_avg) {
            type->SetUINT32(kMtAudioAvgBytesPerSecond,
                            static_cast<UINT32>(is_output ? std::max(8, bitrate_kbps * 1000 / 8)
                                                          : sample_rate * channels * 2));
        }
        return S_OK;
    };
    bool configured = false;
    int configured_channels = 1;
    HRESULT last_type_error = E_FAIL;
    for (int channels = source_channels; channels <= 2 && !configured; ++channels) {
        for (const bool input_first : {false, true}) {
            for (int out_variant = 0; out_variant < 6 && !configured; ++out_variant) {
                for (int in_variant = 0; in_variant < 5 && !configured; ++in_variant) {
                    ComPtr<IMFMediaType> output_type;
                    ComPtr<IMFMediaType> input_type;
                    hr = make_type(kAudioFormatMp3, out_variant, true, channels, output_type);
                    if (FAILED(hr) || !output_type) {
                        last_type_error = FAILED(hr) ? hr : E_OUTOFMEMORY;
                        continue;
                    }
                    hr = make_type(kAudioFormatPcm, in_variant, false, channels, input_type);
                    if (FAILED(hr) || !input_type) {
                        last_type_error = FAILED(hr) ? hr : E_OUTOFMEMORY;
                        continue;
                    }
                    // 有些编码器要求先设输入类型、再设输出类型；两种顺序都试。
                    HRESULT first_hr = S_OK;
                    HRESULT second_hr = S_OK;
                    if (input_first) {
                        first_hr = encoder->SetInputType(0, input_type.Get(), 0);
                        second_hr = SUCCEEDED(first_hr)
                                        ? encoder->SetOutputType(0, output_type.Get(), 0)
                                        : first_hr;
                    } else {
                        first_hr = encoder->SetOutputType(0, output_type.Get(), 0);
                        second_hr = SUCCEEDED(first_hr)
                                        ? encoder->SetInputType(0, input_type.Get(), 0)
                                        : first_hr;
                    }
                    if (SUCCEEDED(first_hr) && SUCCEEDED(second_hr)) {
                        configured = true;
                        configured_channels = channels;
                    } else {
                        last_type_error = FAILED(second_hr) ? second_hr : first_hr;
                    }
                }
            }
        }
        // 合成 media type 都被拒时，直接使用编码器自己枚举出的可用类型（GetOutputAvailableType /
        // GetInputAvailableType），这是 MF 编码器的规范协商方式（部分系统 MP3 编码器只接受
        // 它自己返回的完整类型对象）。每个输出类型重激活一次编码器避免状态残留。
        if (!configured) {
            const auto reactivate = [&]() -> HRESULT {
                encoder.Reset();
                return activate->ActivateObject(__uuidof(IMFTransform),
                                                reinterpret_cast<void**>(encoder.GetAddressOf()));
            };
            for (DWORD out_index = 0; !configured; ++out_index) {
                ComPtr<IMFMediaType> output_type;
                if (FAILED(reactivate())) {
                    break;
                }
                if (FAILED(encoder->GetOutputAvailableType(0, out_index, output_type.GetAddressOf())) ||
                    !output_type) {
                    break;
                }
                UINT32 output_sr = 0;
                UINT32 output_channels = 0;
                output_type->GetUINT32(kMtAudioSamplesPerSecond, &output_sr);
                output_type->GetUINT32(kMtAudioNumChannels, &output_channels);
                if (output_sr != 0 && output_sr != static_cast<UINT32>(sample_rate)) {
                    continue;
                }
                if (output_channels && output_channels != static_cast<UINT32>(channels)) continue;
                if (FAILED(encoder->SetOutputType(0, output_type.Get(), 0))) {
                    continue;
                }
                for (DWORD in_index = 0; !configured; ++in_index) {
                    ComPtr<IMFMediaType> input_type;
                    if (FAILED(encoder->GetInputAvailableType(0, in_index,
                                                              input_type.GetAddressOf())) ||
                        !input_type) {
                        break;
                    }
                    UINT32 input_sr = 0;
                    UINT32 input_channels = 1;
                    input_type->GetUINT32(kMtAudioSamplesPerSecond, &input_sr);
                    input_type->GetUINT32(kMtAudioNumChannels, &input_channels);
                    if (input_sr != 0 && input_sr != static_cast<UINT32>(sample_rate)) {
                        continue;
                    }
                    if (input_channels != static_cast<UINT32>(channels)) continue;
                    if (SUCCEEDED(encoder->SetInputType(0, input_type.Get(), 0))) {
                        configured = true;
                        configured_channels = static_cast<int>(std::max<UINT32>(1, input_channels));
                    }
                }
            }
        }
    }
    if (!configured) {
        return std::unexpected("MP3 编码器不接受 PCM16 输入/MP3 输出类型 HRESULT " +
                               hresult_text(last_type_error) +
                               "；编码器可用类型：" + describe_encoder_types(encoder.Get()));
    }

    encoder->ProcessMessage(MFT_MESSAGE_COMMAND_FLUSH, 0);
    encoder->ProcessMessage(MFT_MESSAGE_NOTIFY_BEGIN_STREAMING, 0);
    encoder->ProcessMessage(MFT_MESSAGE_NOTIFY_START_OF_STREAM, 0);

    std::vector<BYTE> encoded;
    auto drain = [&]() -> HRESULT {
        for (;;) {
            MFT_OUTPUT_STREAM_INFO stream_info{};
            HRESULT result = encoder->GetOutputStreamInfo(0, &stream_info);
            if (FAILED(result)) {
                return result;
            }
            ComPtr<IMFSample> fallback_sample;
            MFT_OUTPUT_DATA_BUFFER data{};
            data.dwStreamID = 0;
            if ((stream_info.dwFlags & MFT_OUTPUT_STREAM_PROVIDES_SAMPLES) == 0) {
                ComPtr<IMFMediaBuffer> buffer;
                result = api.create_memory_buffer(
                    std::max<DWORD>(stream_info.cbSize, 64 * 1024), buffer.GetAddressOf());
                if (FAILED(result) || !buffer) {
                    return FAILED(result) ? result : E_OUTOFMEMORY;
                }
                result = api.create_sample(fallback_sample.GetAddressOf());
                if (FAILED(result) || !fallback_sample) {
                    return FAILED(result) ? result : E_OUTOFMEMORY;
                }
                fallback_sample->AddBuffer(buffer.Get());
                data.pSample = fallback_sample.Get();
            }
            DWORD status = 0;
            result = encoder->ProcessOutput(0, 1, &data, &status);
            if (result == MF_E_TRANSFORM_NEED_MORE_INPUT) {
                if (data.pEvents != nullptr) data.pEvents->Release();
                return S_OK;
            }
            if (FAILED(result)) {
                if (data.pEvents != nullptr) data.pEvents->Release();
                return result;
            }
            ComPtr<IMFSample> produced;
            if (data.pSample != nullptr) {
                if (data.pSample == fallback_sample.Get()) {
                    produced = fallback_sample;
                } else {
                    produced.Attach(data.pSample);
                }
            } else {
                produced = fallback_sample;
            }
            if (data.pEvents != nullptr) data.pEvents->Release();
            if (produced) {
                ComPtr<IMFMediaBuffer> contiguous;
                if (SUCCEEDED(produced->ConvertToContiguousBuffer(contiguous.GetAddressOf())) &&
                    contiguous) {
                    BYTE* bytes = nullptr;
                    DWORD length = 0;
                    if (SUCCEEDED(contiguous->Lock(&bytes, nullptr, &length)) && bytes != nullptr) {
                        encoded.insert(encoded.end(), bytes, bytes + length);
                        contiguous->Unlock();
                    }
                }
            }
            // 输出 buffer 未写满时继续循环；NEED_MORE_INPUT 会退出。
        }
    };

    const size_t chunk_frames = static_cast<size_t>(std::max(1, sample_rate / 10));
    const size_t frames = pcm.size() / source_channels;
    LONGLONG timestamp = 0;
    for (size_t offset = 0; offset < frames; offset += chunk_frames) {
        const size_t chunk = std::min(chunk_frames, frames - offset);
        std::vector<int16_t> stereo;
        const int16_t* source = pcm.data() + offset * source_channels;
        if (configured_channels == 2 && source_channels == 1) {
            stereo.resize(chunk * 2);
            for (size_t i = 0; i < chunk; ++i) {
                stereo[i * 2] = pcm[offset + i];
                stereo[i * 2 + 1] = pcm[offset + i];
            }
            source = stereo.data();
        }
        const size_t sample_count = chunk * static_cast<size_t>(configured_channels);
        const DWORD bytes = static_cast<DWORD>(sample_count * sizeof(int16_t));
        ComPtr<IMFMediaBuffer> buffer;
        hr = api.create_memory_buffer(bytes, buffer.GetAddressOf());
        if (FAILED(hr) || !buffer) {
            return std::unexpected("MFCreateMemoryBuffer 失败 HRESULT " + hresult_text(hr));
        }
        BYTE* data = nullptr;
        DWORD max_length = 0;
        hr = buffer->Lock(&data, &max_length, nullptr);
        if (FAILED(hr) || data == nullptr) {
            return std::unexpected("IMFMediaBuffer::Lock 失败 HRESULT " + hresult_text(hr));
        }
        std::memcpy(data, source, bytes);
        buffer->Unlock();
        buffer->SetCurrentLength(bytes);
        ComPtr<IMFSample> sample;
        hr = api.create_sample(sample.GetAddressOf());
        if (FAILED(hr) || !sample) {
            return std::unexpected("MFCreateSample 失败 HRESULT " + hresult_text(hr));
        }
        sample->AddBuffer(buffer.Get());
        const LONGLONG duration =
            static_cast<LONGLONG>(10'000'000.0 * static_cast<double>(chunk) / sample_rate);
        sample->SetSampleTime(timestamp);
        sample->SetSampleDuration(duration);
        hr = encoder->ProcessInput(0, sample.Get(), 0);
        if (FAILED(hr)) {
            return std::unexpected("MP3 编码器 ProcessInput 失败 HRESULT " + hresult_text(hr));
        }
        timestamp += duration;
        hr = drain();
        if (FAILED(hr)) {
            return std::unexpected("MP3 编码器 ProcessOutput 失败 HRESULT " + hresult_text(hr));
        }
    }
    encoder->ProcessMessage(MFT_MESSAGE_NOTIFY_END_OF_STREAM, 0);
    hr = encoder->ProcessMessage(MFT_MESSAGE_COMMAND_DRAIN, 0);
    if (FAILED(hr)) {
        return std::unexpected("MP3 编码器开始排空失败 HRESULT " + hresult_text(hr));
    }
    hr = drain();
    if (FAILED(hr)) {
        return std::unexpected("MP3 编码器 flush ProcessOutput 失败 HRESULT " + hresult_text(hr));
    }
    encoder->ProcessMessage(MFT_MESSAGE_NOTIFY_END_STREAMING, 0);
    encoder.Reset();
    activate->ShutdownObject();
    if (encoded.empty()) {
        return std::unexpected("MP3 编码器没有输出任何帧（系统编码器不可用）");
    }
    std::ofstream stream(path, std::ios::binary);
    if (!stream) {
        return std::unexpected("无法写输出 MP3：" + path.string());
    }
    stream.write(reinterpret_cast<const char*>(encoded.data()),
                 static_cast<std::streamsize>(encoded.size()));
    return {};
}
std::expected<void, std::string> encode_with_media_foundation(
    const std::filesystem::path& path, std::span<const int16_t> pcm, int sample_rate,
    int channels, AudioFormat format, int bitrate_kbps) {
    auto sink = open_sink_writer(path, format, sample_rate, channels, bitrate_kbps);
    if (!sink) {
        return std::unexpected(sink.error());
    }
    auto written = write_pcm_to_sink(*sink, std::as_bytes(pcm), sample_rate, channels * sizeof(std::int16_t));
    if (!written) {
        return written;
    }
    const HRESULT hr = sink->writer->Finalize();
    if (FAILED(hr)) {
        return std::unexpected("IMFSinkWriter::Finalize 失败 HRESULT " + hresult_text(hr));
    }
    return {};
}

#endif  // _WIN32

}  // namespace

std::optional<AudioFormat> parse_audio_format(std::string_view text) {
    std::string value(text);
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (value == "wav" || value == ".wav") return AudioFormat::Wav;
    if (value == "flac" || value == ".flac") return AudioFormat::Flac;
    if (value == "mp3" || value == ".mp3") return AudioFormat::Mp3;
    if (value == "m4a" || value == ".m4a" || value == "aac" || value == ".aac")
        return AudioFormat::M4a;
    return std::nullopt;
}

std::string_view audio_format_name(AudioFormat format) {
    switch (format) {
        case AudioFormat::Wav:
            return "wav";
        case AudioFormat::Flac:
            return "flac";
        case AudioFormat::Mp3:
            return "mp3";
        case AudioFormat::M4a:
            return "m4a";
    }
    return "wav";
}

std::expected<void, std::string> encode_flac_pcm24_file(const std::filesystem::path& path,
    std::span<const std::int32_t> pcm, int sample_rate, int channels) {
    if (sample_rate <= 0 || (channels != 1 && channels != 2) || pcm.size() % channels != 0) {
        return std::unexpected("PCM24 输入采样率或声道数非法");
    }
#if defined(_WIN32)
    std::vector<std::byte> packed;
    packed.reserve(pcm.size() * 3);
    for (const auto sample : pcm) {
        const auto bits = static_cast<std::uint32_t>(std::clamp(sample, -8388608, 8388607));
        for (const auto shift : {0, 8, 16}) packed.push_back(static_cast<std::byte>((bits >> shift) & 0xff));
    }
    auto sink = open_sink_writer(path, AudioFormat::Flac, sample_rate, channels, 192, 24);
    if (!sink) return std::unexpected(sink.error());
    if (auto written = write_pcm_to_sink(*sink, packed, sample_rate, channels * 3); !written) return written;
    if (const HRESULT hr = sink->writer->Finalize(); FAILED(hr)) {
        return std::unexpected("IMFSinkWriter::Finalize 失败 HRESULT " + hresult_text(hr));
    }
    return {};
#else
    return std::unexpected("FLAC PCM24 需要 Windows Media Foundation");
#endif
}

std::expected<void, std::string> encode_pcm16_file(const std::filesystem::path& path,
                                                  std::span<const std::int16_t> pcm,
                                                  int sample_rate, int channels,
                                                  AudioFormat format, int bitrate_kbps) {
    try {
        if (sample_rate <= 0 || (channels != 1 && channels != 2) || pcm.size() % channels != 0) {
            return std::unexpected("PCM16 输入采样率或声道数非法");
        }
        if (format == AudioFormat::Wav) return std::unexpected("此编码入口需要 FLAC、MP3 或 M4A");
#if defined(_WIN32)
        if (format == AudioFormat::Mp3) {
            return encode_mp3_with_mft(path, pcm, sample_rate, channels, bitrate_kbps);
        }
        if (format == AudioFormat::M4a) {
            // 部分系统的 MP4 SinkWriter 只认 .mp4 扩展名：失败时写临时 .mp4 再改名。
            auto direct = encode_with_media_foundation(path, pcm, sample_rate, channels, format, bitrate_kbps);
            if (direct) {
                return direct;
            }
            if (path.extension() != ".m4a") {
                return direct;
            }
            std::filesystem::path temp = path;
            temp.replace_extension(".mp4.tmp.mp4");
            std::error_code ec;
            std::filesystem::remove(temp, ec);
            auto fallback = encode_with_media_foundation(temp, pcm, sample_rate, channels, format, bitrate_kbps);
            if (!fallback) {
                std::filesystem::remove(temp, ec);
                return direct;
            }
            std::filesystem::remove(path, ec);
            std::filesystem::rename(temp, path, ec);
            if (ec) {
                return std::unexpected("M4A 转码成功但重命名失败：" + ec.message() + "（临时文件：" +
                                       temp.string() + "）");
            }
            return {};
        }
        return encode_with_media_foundation(path, pcm, sample_rate, channels, format, bitrate_kbps);
#else
        return std::unexpected("--format flac/mp3/m4a 仅支持 Windows Media Foundation；"
                               "非 Windows 平台请输出 WAV 后用 ffmpeg/PyAV 转码");
#endif
    } catch (const std::exception& error) {
        return std::unexpected(std::string("写输出音频失败：") + error.what());
    }
}

std::expected<void, std::string> write_audio_file(const std::filesystem::path& path,
                                                  const torch::Tensor& samples,
                                                  int sample_rate,
                                                  const AudioWriteOptions& options) {
    try {
        if (sample_rate <= 0) return std::unexpected("输出采样率非法：" + std::to_string(sample_rate));
        const auto values = flatten_samples(samples);
        if (options.format == AudioFormat::Wav) return write_wav(path, values, sample_rate, options.wav_bits);
        return encode_pcm16_file(path, quantize_pcm16(values), sample_rate, 1, options.format, options.bitrate_kbps);
    } catch (const std::exception& error) {
        return std::unexpected(std::string("写输出音频失败：") + error.what());
    }
}

std::expected<void, std::string> write_float_wave_file(const std::filesystem::path& path,
                                                      const torch::Tensor& interleaved,
                                                      int sample_rate, int channels) {
    try {
        return write_wav(path, flatten_samples(interleaved), sample_rate, 32, channels);
    } catch (const std::exception& error) {
        return std::unexpected(std::string("写 WAV 失败: ") + error.what());
    }
}

std::expected<void, std::string> write_pcm_wave_file(const std::filesystem::path& path,
    const torch::Tensor& interleaved, int sample_rate, int channels, int bits) {
    if (bits != 16 && bits != 24) return std::unexpected("PCM WAV 位深需要 16 或 24");
    try {
        if (!torch::isfinite(interleaved).all().item<bool>()) return std::unexpected("PCM WAV 音频包含非有限值");
        return write_wav(path, flatten_samples(interleaved), sample_rate, bits, channels, false);
    } catch (const std::exception& error) {
        return std::unexpected(std::string("写 PCM WAV 失败: ") + error.what());
    }
}

std::vector<FormatProbeResult> probe_media_foundation_encoders() {
    std::vector<FormatProbeResult> results;
    for (const auto& [format, name] :
         {std::pair{AudioFormat::Flac, "flac"}, std::pair{AudioFormat::Mp3, "mp3"},
          std::pair{AudioFormat::M4a, "m4a"}}) {
        FormatProbeResult result;
        result.format = name;
        std::error_code ec;
        const auto temp = std::filesystem::temp_directory_path(ec) /
                          ("rvc_probe_" + std::string(name) + "." + name);
        if (ec) {
            result.detail = "无法创建临时目录：" + ec.message();
            results.push_back(std::move(result));
            continue;
        }
        std::filesystem::remove(temp, ec);
        torch::Tensor silence = torch::zeros({48000 / 20});
        AudioWriteOptions options;
        options.format = format;
        options.bitrate_kbps = 128;
        auto written = write_audio_file(temp, silence, 48000, options);
        std::error_code size_ec;
        const auto size = std::filesystem::file_size(temp, size_ec);
        if (written && !size_ec && size > 0) {
            result.available = true;
            result.detail = "ok（0.05s 静音试写，文件 " + std::to_string(size) + " 字节）";
        } else {
            result.detail = written ? "试写文件为空" : written.error();
        }
        std::filesystem::remove(temp, ec);
        results.push_back(std::move(result));
    }
    return results;
}

}  // namespace rvc::io
