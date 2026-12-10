#include "server/audio_encode.hpp"

#include <windows.h>
#include <mfapi.h>
#include <mferror.h>
#include <mfidl.h>
#include <mftransform.h>
#include <wrl/client.h>

#ifdef GSV_HAVE_SNDFILE
#include <sndfile.h>
#endif

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <format>
#include <memory>
#include <stdexcept>
#include <type_traits>

namespace gsv::http_audio {
namespace {
using Microsoft::WRL::ComPtr;

void check(HRESULT result, const char* operation) {
    if (FAILED(result)) {
        throw std::runtime_error(std::format("{} failed (HRESULT 0x{:08X})",
                                            operation, static_cast<unsigned long>(result)));
    }
}

class MediaFoundation {
public:
    MediaFoundation() {
        if (!library) throw std::runtime_error("AAC requires Windows Media Foundation");
        create_type = get<decltype(create_type)>("MFCreateMediaType");
        create_sample = get<decltype(create_sample)>("MFCreateSample");
        create_buffer = get<decltype(create_buffer)>("MFCreateMemoryBuffer");
        enum_transforms = get<decltype(enum_transforms)>("MFTEnumEx");
        shutdown = get<decltype(shutdown)>("MFShutdown");
        const auto start = get<decltype(&MFStartup)>("MFStartup");
        check(start(MF_VERSION, MFSTARTUP_NOSOCKET), "MFStartup");
    }
    ~MediaFoundation() { shutdown(); }
    MediaFoundation(const MediaFoundation&) = delete;
    MediaFoundation& operator=(const MediaFoundation&) = delete;

    decltype(&MFCreateMediaType) create_type{};
    decltype(&MFCreateSample) create_sample{};
    decltype(&MFCreateMemoryBuffer) create_buffer{};
    decltype(&MFTEnumEx) enum_transforms{};

private:
    std::unique_ptr<std::remove_pointer_t<HMODULE>, decltype(&FreeLibrary)> library{
        LoadLibraryExW(L"mfplat.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32), FreeLibrary};
    decltype(&MFShutdown) shutdown{};

    template<class Function>
    Function get(const char* name) {
        const auto symbol = GetProcAddress(library.get(), name);
        if (!symbol) throw std::runtime_error(std::string("Missing Media Foundation export: ") + name);
        return reinterpret_cast<Function>(symbol);
    }
};

struct Apartment {
    HRESULT result = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    Apartment() {
        if (result != RPC_E_CHANGED_MODE) check(result, "CoInitializeEx");
    }
    ~Apartment() { if (SUCCEEDED(result)) CoUninitialize(); }
};

struct Activations {
    IMFActivate** entries = nullptr;
    UINT32 count = 0;
    ~Activations() {
        for (UINT32 i = 0; i < count; ++i) entries[i]->Release();
        CoTaskMemFree(entries);
    }
};

void configure_audio(IMFMediaType& type, const GUID& subtype, UINT32 rate) {
    check(type.SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Audio), "Set major type");
    check(type.SetGUID(MF_MT_SUBTYPE, subtype), "Set audio subtype");
    check(type.SetUINT32(MF_MT_AUDIO_NUM_CHANNELS, 1), "Set channel count");
    check(type.SetUINT32(MF_MT_AUDIO_BITS_PER_SAMPLE, 16), "Set sample size");
    check(type.SetUINT32(MF_MT_AUDIO_SAMPLES_PER_SECOND, rate), "Set sample rate");
}

std::string encode_aac(std::span<const std::int16_t> pcm, int rate) {
    if (rate != 44100 && rate != 48000) throw std::invalid_argument("AAC requires 44100 or 48000 Hz");
    Apartment apartment;
    MediaFoundation mf;
    Activations matches;
    const MFT_REGISTER_TYPE_INFO input_info{MFMediaType_Audio, MFAudioFormat_PCM};
    const MFT_REGISTER_TYPE_INFO output_info{MFMediaType_Audio, MFAudioFormat_AAC};
    check(mf.enum_transforms(MFT_CATEGORY_AUDIO_ENCODER, MFT_ENUM_FLAG_SYNCMFT | MFT_ENUM_FLAG_SORTANDFILTER,
                             &input_info, &output_info, &matches.entries, &matches.count), "Find AAC encoder");
    if (matches.count == 0) throw std::runtime_error("No Media Foundation AAC encoder is installed");
    ComPtr<IMFTransform> encoder;
    check(matches.entries[0]->ActivateObject(IID_PPV_ARGS(&encoder)), "Activate AAC encoder");

    ComPtr<IMFMediaType> output;
    check(mf.create_type(&output), "Create AAC media type");
    configure_audio(*output.Get(), MFAudioFormat_AAC, rate);
    check(output->SetUINT32(MF_MT_AUDIO_AVG_BYTES_PER_SECOND, 24000), "Set AAC bitrate");
    check(output->SetUINT32(MF_MT_AAC_PAYLOAD_TYPE, 1), "Set ADTS framing");
    check(encoder->SetOutputType(0, output.Get(), 0), "Set AAC output type");
    ComPtr<IMFMediaType> input;
    check(mf.create_type(&input), "Create PCM media type");
    configure_audio(*input.Get(), MFAudioFormat_PCM, rate);
    check(input->SetUINT32(MF_MT_AUDIO_BLOCK_ALIGNMENT, 2), "Set PCM alignment");
    check(input->SetUINT32(MF_MT_AUDIO_AVG_BYTES_PER_SECOND, rate * 2), "Set PCM bitrate");
    check(encoder->SetInputType(0, input.Get(), 0), "Set AAC input type");
    check(encoder->ProcessMessage(MFT_MESSAGE_NOTIFY_BEGIN_STREAMING, 0), "Begin AAC stream");
    check(encoder->ProcessMessage(MFT_MESSAGE_NOTIFY_START_OF_STREAM, 0), "Start AAC stream");

    MFT_OUTPUT_STREAM_INFO stream{};
    check(encoder->GetOutputStreamInfo(0, &stream), "Get AAC buffer requirements");
    std::string encoded;
    const auto drain_output = [&] {
        for (;;) {
            ComPtr<IMFSample> sample;
            if (!(stream.dwFlags & MFT_OUTPUT_STREAM_PROVIDES_SAMPLES)) {
                ComPtr<IMFMediaBuffer> buffer;
                check(mf.create_sample(&sample), "Create AAC output sample");
                check(mf.create_buffer(std::max<DWORD>(stream.cbSize, 8192), &buffer), "Create AAC output buffer");
                check(sample->AddBuffer(buffer.Get()), "Attach AAC output buffer");
            }
            MFT_OUTPUT_DATA_BUFFER result{};
            result.pSample = sample.Get();
            DWORD flags = 0;
            const HRESULT status = encoder->ProcessOutput(0, 1, &result, &flags);
            if (result.pEvents) result.pEvents->Release();
            if (result.pSample != sample.Get()) sample.Attach(result.pSample);
            if (status == MF_E_TRANSFORM_NEED_MORE_INPUT) return;
            check(status, "Encode AAC frame");
            if (!sample) throw std::runtime_error("AAC encoder returned no sample");
            ComPtr<IMFMediaBuffer> buffer;
            check(sample->ConvertToContiguousBuffer(&buffer), "Get AAC frame");
            BYTE* bytes = nullptr;
            DWORD size = 0;
            check(buffer->Lock(&bytes, nullptr, &size), "Read AAC frame");
            try {
                encoded.append(reinterpret_cast<const char*>(bytes), size);
            } catch (...) {
                buffer->Unlock();
                throw;
            }
            check(buffer->Unlock(), "Unlock AAC output");
        }
    };

    constexpr std::size_t frames = 1024;
    const auto timestamp = [rate](std::size_t position) { return position * 10000000LL / rate; };
    for (std::size_t pos = 0; pos < pcm.size(); pos += frames) {
        const auto count = std::min(frames, pcm.size() - pos);
        ComPtr<IMFSample> sample;
        ComPtr<IMFMediaBuffer> buffer;
        check(mf.create_sample(&sample), "Create PCM sample");
        check(mf.create_buffer(frames * sizeof(std::int16_t), &buffer), "Allocate PCM sample");
        BYTE* bytes = nullptr;
        check(buffer->Lock(&bytes, nullptr, nullptr), "Write PCM sample");
        std::memcpy(bytes, pcm.data() + pos, count * sizeof(std::int16_t));
        std::memset(bytes + count * sizeof(std::int16_t), 0, (frames - count) * sizeof(std::int16_t));
        check(buffer->Unlock(), "Unlock PCM sample");
        check(buffer->SetCurrentLength(frames * sizeof(std::int16_t)), "Set PCM frame length");
        check(sample->AddBuffer(buffer.Get()), "Attach PCM sample");
        check(sample->SetSampleTime(timestamp(pos)), "Set PCM timestamp");
        check(sample->SetSampleDuration(timestamp(pos + frames) - timestamp(pos)), "Set PCM duration");
        check(encoder->ProcessInput(0, sample.Get(), 0), "Submit PCM to AAC encoder");
        drain_output();
    }
    check(encoder->ProcessMessage(MFT_MESSAGE_NOTIFY_END_OF_STREAM, 0), "End AAC stream");
    check(encoder->ProcessMessage(MFT_MESSAGE_COMMAND_DRAIN, 0), "Drain AAC stream");
    drain_output();
    if (encoded.size() < 7 || std::uint8_t(encoded[0]) != 0xff || (std::uint8_t(encoded[1]) & 0xf6) != 0xf0) {
        throw std::runtime_error("AAC encoder did not emit ADTS");
    }
    return encoded;
}

#ifdef GSV_HAVE_SNDFILE
struct OggBuffer {
    std::string data;
    sf_count_t position = 0;

    static OggBuffer& from(void* state) { return *static_cast<OggBuffer*>(state); }
    static sf_count_t length(void* state) { return static_cast<sf_count_t>(from(state).data.size()); }
    static sf_count_t tell(void* state) { return from(state).position; }
    static sf_count_t seek(sf_count_t offset, int origin, void* state) {
        auto& buffer = from(state);
        const auto base = origin == SEEK_CUR ? tell(state) : origin == SEEK_END ? length(state) : 0;
        if (offset < -base || offset > length(state) - base) return -1;
        return buffer.position = base + offset;
    }
    static sf_count_t read(void* dest, sf_count_t count, void* state) {
        auto& buffer = from(state);
        count = std::min(count, length(state) - buffer.position);
        if (count <= 0) return 0;
        std::memcpy(dest, buffer.data.data() + buffer.position, static_cast<std::size_t>(count));
        buffer.position += count;
        return count;
    }
    static sf_count_t write(const void* src, sf_count_t count, void* state) {
        auto& buffer = from(state);
        try {
            if (count < 0 || static_cast<std::uint64_t>(count) > buffer.data.max_size() - buffer.position) return 0;
            const auto end = buffer.position + count;
            if (end > length(state)) buffer.data.resize(static_cast<std::size_t>(end));
            std::memcpy(buffer.data.data() + buffer.position, src, static_cast<std::size_t>(count));
            buffer.position = end;
            return count;
        } catch (...) {
            return 0;
        }
    }
};

std::string encode_ogg(std::span<const std::int16_t> pcm, int rate) {
    OggBuffer buffer;
    SF_INFO format{};
    format.samplerate = rate;
    format.channels = 1;
    format.format = SF_FORMAT_OGG | SF_FORMAT_VORBIS;
    SF_VIRTUAL_IO io{OggBuffer::length, OggBuffer::seek, OggBuffer::read, OggBuffer::write, OggBuffer::tell};
    std::unique_ptr<SNDFILE, decltype(&sf_close)> file(sf_open_virtual(&io, SFM_WRITE, &format, &buffer), sf_close);
    if (!file) throw std::runtime_error(sf_strerror(nullptr));
    if (sf_writef_short(file.get(), pcm.data(), static_cast<sf_count_t>(pcm.size())) !=
        static_cast<sf_count_t>(pcm.size())) {
        throw std::runtime_error(sf_strerror(file.get()));
    }
    if (sf_close(file.release()) != 0 || !buffer.data.starts_with("OggS")) {
        throw std::runtime_error("Failed to finalize Ogg/Vorbis");
    }
    return std::move(buffer.data);
}
#endif
}

std::string encode(std::string_view format, std::span<const std::int16_t> pcm, int rate) {
    if (format == "aac") return encode_aac(pcm, rate);
#ifdef GSV_HAVE_SNDFILE
    if (format == "ogg") return encode_ogg(pcm, rate);
#else
    if (format == "ogg") throw std::invalid_argument("OGG requires a build configured with GSV_SNDFILE_ROOT");
#endif
    throw std::invalid_argument("Unsupported compressed audio format");
}
}
