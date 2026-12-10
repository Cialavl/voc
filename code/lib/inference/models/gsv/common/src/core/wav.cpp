// ============================================================================
// gsv_cpp —— src/core/wav.cpp
// ============================================================================
#include "core/wav.hpp"

#include "core/log.hpp"
#include "core/utf8.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace gsv::core {
namespace {

void write_u16(std::ofstream& out, std::uint16_t value) {
    const char bytes[2] = {static_cast<char>(value & 0xFFu), static_cast<char>((value >> 8) & 0xFFu)};
    out.write(bytes, 2);
}

void write_u32(std::ofstream& out, std::uint32_t value) {
    const char bytes[4] = {static_cast<char>(value & 0xFFu), static_cast<char>((value >> 8) & 0xFFu),
                           static_cast<char>((value >> 16) & 0xFFu), static_cast<char>((value >> 24) & 0xFFu)};
    out.write(bytes, 4);
}

void write_tag(std::ofstream& out, const char (&tag)[5]) { out.write(tag, 4); }

std::uint16_t read_u16(const std::uint8_t* p) { return static_cast<std::uint16_t>(p[0] | (p[1] << 8)); }
std::uint32_t read_u32(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
           (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24);
}
std::int16_t read_i16(const std::uint8_t* p) { return static_cast<std::int16_t>(read_u16(p)); }
std::int32_t read_i32(const std::uint8_t* p) { return static_cast<std::int32_t>(read_u32(p)); }

}  // namespace

void write_wav_pcm16(const std::filesystem::path& path, std::span<const float> samples, std::size_t frames,
                     const WavSpec& spec) {
    if (spec.channels <= 0 || spec.sample_rate <= 0) {
        throw std::invalid_argument("write_wav_pcm16: channels/sample_rate 必须为正");
    }
    const std::size_t expected = frames * static_cast<std::size_t>(spec.channels);
    if (samples.size() < expected) {
        throw std::invalid_argument("write_wav_pcm16: 样本数小于 frames*channels");
    }
    const std::uint64_t data_bytes64 = static_cast<std::uint64_t>(expected) * 2u;
    const std::uint64_t riff_bytes64 = 36u + data_bytes64;
    if (riff_bytes64 > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("write_wav_pcm16: 波形超过 4 GB，WAV/RIFF 无法表示");
    }

    std::filesystem::create_directories(path.parent_path());
    std::ofstream out;
    out.open(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("write_wav_pcm16: 无法写入 " + utf8::to_utf8(path));
    }

    const auto data_bytes = static_cast<std::uint32_t>(data_bytes64);
    const auto byte_rate = static_cast<std::uint32_t>(spec.sample_rate * spec.channels * 2);
    const auto block_align = static_cast<std::uint16_t>(spec.channels * 2);

    write_tag(out, "RIFF");
    write_u32(out, 36u + data_bytes);
    write_tag(out, "WAVE");
    write_tag(out, "fmt ");
    write_u32(out, 16);                                   // fmt chunk 大小（PCM 固定 16）
    write_u16(out, 1);                                    // audio_format = PCM
    write_u16(out, static_cast<std::uint16_t>(spec.channels));
    write_u32(out, static_cast<std::uint32_t>(spec.sample_rate));
    write_u32(out, byte_rate);
    write_u16(out, block_align);
    write_u16(out, 16);                                   // bits per sample
    write_tag(out, "data");
    write_u32(out, data_bytes);

    // 分块转换，避免为长音频额外分配一份完整 int16 缓冲
    constexpr std::size_t kChunkSamples = 1u << 16;
    std::vector<char> buffer;
    buffer.resize(kChunkSamples * 2);
    std::size_t offset = 0;
    while (offset < expected) {
        const std::size_t count = std::min(kChunkSamples, expected - offset);
        for (std::size_t i = 0; i < count; ++i) {
            const auto sample = pcm16_sample(samples[offset + i], spec.conversion);
            buffer[i * 2] = static_cast<char>(sample & 0xFF);
            buffer[i * 2 + 1] = static_cast<char>((sample >> 8) & 0xFF);
        }
        out.write(buffer.data(), static_cast<std::streamsize>(count * 2));
        offset += count;
    }
    out.flush();
    if (!out) {
        throw std::runtime_error("write_wav_pcm16: 写入过程中出错 " + utf8::to_utf8(path));
    }
}

void write_wav_float32(const std::filesystem::path& path, std::span<const float> samples, std::size_t frames,
                       const WavSpec& spec) {
    if (spec.channels <= 0 || spec.sample_rate <= 0) {
        throw std::invalid_argument("write_wav_float32: channels/sample_rate 必须为正");
    }
    const std::size_t expected = frames * static_cast<std::size_t>(spec.channels);
    if (samples.size() < expected) {
        throw std::invalid_argument("write_wav_float32: 样本数小于 frames*channels");
    }
    const std::uint64_t data_bytes64 = static_cast<std::uint64_t>(expected) * 4u;
    const std::uint64_t riff_bytes64 = 36u + data_bytes64;
    if (riff_bytes64 > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("write_wav_float32: 波形超过 4 GB，WAV/RIFF 无法表示");
    }
    std::filesystem::create_directories(path.parent_path());
    std::ofstream out;
    out.open(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("write_wav_float32: 无法写入 " + utf8::to_utf8(path));
    }
    const auto data_bytes = static_cast<std::uint32_t>(data_bytes64);
    const auto byte_rate = static_cast<std::uint32_t>(spec.sample_rate * spec.channels * 4);
    const auto block_align = static_cast<std::uint16_t>(spec.channels * 4);

    write_tag(out, "RIFF");
    write_u32(out, 36u + data_bytes);
    write_tag(out, "WAVE");
    write_tag(out, "fmt ");
    write_u32(out, 16);  // PCM/float 最小 fmt 块
    write_u16(out, 3);   // WAVE_FORMAT_IEEE_FLOAT
    write_u16(out, static_cast<std::uint16_t>(spec.channels));
    write_u32(out, static_cast<std::uint32_t>(spec.sample_rate));
    write_u32(out, byte_rate);
    write_u16(out, block_align);
    write_u16(out, 32);  // bits per sample
    write_tag(out, "data");
    write_u32(out, data_bytes);

    constexpr std::size_t kChunkSamples = 1u << 16;
    std::vector<char> buffer(kChunkSamples * 4);
    std::size_t offset = 0;
    while (offset < expected) {
        const std::size_t count = std::min(kChunkSamples, expected - offset);
        std::memcpy(buffer.data(), samples.data() + offset, count * sizeof(float));
        out.write(buffer.data(), static_cast<std::streamsize>(count * sizeof(float)));
        offset += count;
    }
    out.flush();
    if (!out) {
        throw std::runtime_error("write_wav_float32: 写入过程中出错 " + utf8::to_utf8(path));
    }
}

WavAudio read_wav(const std::filesystem::path& path) {
    std::ifstream in;
    in.open(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("read_wav: 无法打开 " + utf8::to_utf8(path));
    }
    in.seekg(0, std::ios::end);
    const std::streamoff size = in.tellg();
    in.seekg(0, std::ios::beg);
    if (size < 44) {
        throw std::runtime_error("read_wav: 文件过小 " + utf8::to_utf8(path));
    }
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(size));
    in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (std::memcmp(bytes.data(), "RIFF", 4) != 0 || std::memcmp(bytes.data() + 8, "WAVE", 4) != 0) {
        throw std::runtime_error("read_wav: 不是 RIFF/WAVE 文件 " + utf8::to_utf8(path));
    }

    WavAudio audio;
    int audio_format = 0;
    int bits = 0;
    const std::uint8_t* data_ptr = nullptr;
    std::size_t data_size = 0;
    std::size_t offset = 12;
    std::size_t sub_format = 0;
    bool extensible = false;
    while (offset + 8 <= bytes.size()) {
        const std::uint8_t* header = bytes.data() + offset;
        char id[5] = {0};
        std::memcpy(id, header, 4);
        const std::uint32_t chunk_size = read_u32(header + 4);
        const std::size_t body = offset + 8;
        if (body + chunk_size > bytes.size()) {
            break;
        }
        if (std::memcmp(id, "fmt ", 4) == 0 && chunk_size >= 16) {
            audio_format = read_u16(bytes.data() + body);
            audio.channels = read_u16(bytes.data() + body + 2);
            audio.sample_rate = static_cast<int>(read_u32(bytes.data() + body + 4));
            bits = read_u16(bytes.data() + body + 14);
            if (audio_format == 0xFFFE && chunk_size >= 40) {
                extensible = true;
                audio.channel_mask = read_u32(bytes.data() + body + 20);
                sub_format = read_u16(bytes.data() + body + 24);  // subformat GUID 前 2 字节
            }
        } else if (std::memcmp(id, "data", 4) == 0) {
            data_ptr = bytes.data() + body;
            data_size = chunk_size;
        }
        offset = body + chunk_size + (chunk_size & 1u);  // RIFF 偶数对齐
    }
    if (data_ptr == nullptr || audio.channels <= 0 || audio.sample_rate <= 0 || bits <= 0) {
        throw std::runtime_error("read_wav: 缺少 fmt/data 块 " + utf8::to_utf8(path));
    }
    audio.format = extensible ? static_cast<int>(sub_format) : audio_format;
    audio.bits_per_sample = bits;
    const std::size_t bytes_per_sample = static_cast<std::size_t>(bits) / 8u;
    const std::size_t frame_bytes = bytes_per_sample * static_cast<std::size_t>(audio.channels);
    if (frame_bytes == 0) {
        throw std::runtime_error("read_wav: 非法位深 " + utf8::to_utf8(path));
    }
    audio.frames = data_size / frame_bytes;
    audio.samples.resize(audio.frames * static_cast<std::size_t>(audio.channels));

    for (std::size_t i = 0; i < audio.samples.size(); ++i) {
        const std::uint8_t* p = data_ptr + i * bytes_per_sample;
        float value = 0.0F;
        if (audio.format == 3) {  // IEEE float
            if (bits == 32) {
                std::uint32_t raw = read_u32(p);
                float v = 0.0F;
                std::memcpy(&v, &raw, 4);
                value = v;
            } else if (bits == 64) {
                std::uint64_t raw = 0;
                for (int b = 0; b < 8; ++b) {
                    raw |= static_cast<std::uint64_t>(p[b]) << (8 * b);
                }
                double v = 0.0;
                std::memcpy(&v, &raw, 8);
                value = static_cast<float>(v);
            } else {
                throw std::runtime_error("read_wav: 不支持的 float 位深 " + std::to_string(bits));
            }
        } else {  // PCM
            if (bits == 8) {
                value = (static_cast<int>(*p) - 128) / 128.0F;
            } else if (bits == 16) {
                value = static_cast<float>(read_i16(p)) / 32768.0F;
            } else if (bits == 24) {
                const std::int32_t raw = (static_cast<std::int32_t>(p[0]) << 8) | (static_cast<std::int32_t>(p[1]) << 16) |
                                         (static_cast<std::int32_t>(p[2]) << 24);
                value = static_cast<float>(raw >> 8) / 8388608.0F;
            } else if (bits == 32) {
                value = static_cast<float>(static_cast<double>(read_i32(p)) / 2147483648.0);
            } else {
                throw std::runtime_error("read_wav: 不支持的 PCM 位深 " + std::to_string(bits));
            }
        }
        audio.samples[i] = value;
    }
    return audio;
}

std::vector<float> mix_to_mono(const WavAudio& audio) {
    if (audio.channels <= 1) {
        return audio.samples;
    }
    std::vector<float> mono(audio.frames, 0.0F);
    for (std::size_t frame = 0; frame < audio.frames; ++frame) {
        double sum = 0.0;
        for (int ch = 0; ch < audio.channels; ++ch) {
            sum += audio.samples[frame * static_cast<std::size_t>(audio.channels) + static_cast<std::size_t>(ch)];
        }
        mono[frame] = static_cast<float>(sum / static_cast<double>(audio.channels));
    }
    return mono;
}

}  // namespace gsv::core
