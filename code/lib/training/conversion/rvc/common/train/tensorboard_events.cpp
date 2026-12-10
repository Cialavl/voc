#include "lib/training/conversion/rvc/common/train/tensorboard_events.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <format>
#include <limits>
#include <process.h>
#include <stdexcept>
#include <string_view>

namespace rvc::train {
namespace {

using Bytes = std::string;

void little_endian(Bytes& output, std::uint64_t value, int bytes) {
    for (int offset = 0; offset < bytes; ++offset)
        output.push_back(static_cast<char>(value >> (8 * offset)));
}

void big_endian(Bytes& output, std::uint32_t value) {
    for (int offset = 3; offset >= 0; --offset)
        output.push_back(static_cast<char>(value >> (8 * offset)));
}

void varint(Bytes& output, std::uint64_t value) {
    while (value >= 128) {
        output.push_back(static_cast<char>((value & 127) | 128));
        value >>= 7;
    }
    output.push_back(static_cast<char>(value));
}

void integer_field(Bytes& output, unsigned field, std::uint64_t value) {
    varint(output, field << 3);
    varint(output, value);
}

void bytes_field(Bytes& output, unsigned field, std::string_view value) {
    varint(output, (field << 3) | 2);
    varint(output, value.size());
    output += value;
}

template<std::uint32_t Polynomial>
std::uint32_t crc(std::string_view bytes) {
    static constexpr auto table = [] {
        std::array<std::uint32_t, 256> result{};
        for (unsigned i = 0; i < result.size(); ++i) {
            auto value = i;
            for (int bit = 0; bit < 8; ++bit)
                value = (value >> 1) ^ ((value & 1) ? Polynomial : 0);
            result[i] = value;
        }
        return result;
    }();
    std::uint32_t value = 0xffffffff;
    for (const unsigned char byte : bytes) value = table[(value ^ byte) & 255] ^ (value >> 8);
    return ~value;
}

std::uint32_t record_crc(std::string_view bytes) {
    return std::rotr(crc<0x82f63b78>(bytes), 15) + 0xa282ead8;
}

void png_chunk(Bytes& png, std::string_view name, std::string_view data) {
    big_endian(png, static_cast<std::uint32_t>(data.size()));
    const auto start = png.size();
    png += name;
    png += data;
    big_endian(png, crc<0xedb88320>(std::string_view(png).substr(start)));
}

// PNG grayscale scanlines, with stored deflate blocks in a zlib stream.
Bytes spectrum_png(const TrainMelSpectrum& image) {
    float lo = std::numeric_limits<float>::infinity();
    float hi = -lo;
    for (const auto value : image.values) {
        if (!std::isfinite(value)) continue;
        lo = std::min(lo, value);
        hi = std::max(hi, value);
    }
    Bytes pixels;
    for (int bin = image.bins - 1; bin >= 0; --bin) {
        pixels.push_back(0); // PNG filter type None.
        for (int frame = 0; frame < image.frames; ++frame) {
            const auto value = image.values[static_cast<std::size_t>(bin) * image.frames + frame];
            const auto normalized = std::isfinite(value) && hi > lo ? (value - lo) / (hi - lo) : 0.0F;
            pixels.push_back(static_cast<char>(std::lround(255.0F * normalized)));
        }
    }
    Bytes deflate{"\x78\x01", 2};
    for (std::size_t offset = 0; offset < pixels.size();) {
        const auto size = std::min<std::size_t>(65535, pixels.size() - offset);
        deflate.push_back(offset + size == pixels.size() ? 1 : 0);
        little_endian(deflate, size, 2);
        little_endian(deflate, ~size, 2);
        deflate.append(pixels, offset, size);
        offset += size;
    }
    std::uint32_t adler_a = 1, adler_b = 0;
    for (const unsigned char byte : pixels) {
        adler_a = (adler_a + byte) % 65521;
        adler_b = (adler_b + adler_a) % 65521;
    }
    big_endian(deflate, (adler_b << 16) | adler_a);

    Bytes png{"\x89PNG\r\n\x1a\n", 8};
    Bytes header;
    big_endian(header, image.frames);
    big_endian(header, image.bins);
    header += Bytes{"\x08\x00\x00\x00\x00", 5};
    png_chunk(png, "IHDR", header);
    png_chunk(png, "IDAT", deflate);
    png_chunk(png, "IEND", {});
    return png;
}

void image_summary(Bytes& summary, std::string_view tag, const TrainMelSpectrum& image) {
    if (image.frames <= 0 || image.bins <= 0) return;
    Bytes data;
    integer_field(data, 1, image.bins);
    integer_field(data, 2, image.frames);
    integer_field(data, 3, 1);
    bytes_field(data, 4, spectrum_png(image));
    Bytes value;
    bytes_field(value, 1, tag);
    bytes_field(value, 4, data);
    bytes_field(summary, 1, value);
}

double wall_time() {
    return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

Bytes event_header(std::int64_t step) {
    Bytes event;
    varint(event, (1 << 3) | 1); // Event.wall_time, protobuf fixed64.
    little_endian(event, std::bit_cast<std::uint64_t>(wall_time()), 8);
    integer_field(event, 2, step);
    return event;
}

} // namespace

TensorBoardEvents::TensorBoardEvents(const std::filesystem::path& directory) {
    std::filesystem::create_directories(directory);
    static std::atomic<unsigned> serial{0};
    auto name = std::format("events.out.tfevents.{}.voc.{}.{}", static_cast<std::int64_t>(wall_time()),
                            _getpid(), ++serial);
    stream_.exceptions(std::ios::failbit | std::ios::badbit);
    stream_.open(directory / name, std::ios::binary);
    auto event = event_header(0);
    bytes_field(event, 3, "brain.Event:2");
    record(event);
}

void TensorBoardEvents::write(std::int64_t step, std::span<const TrainingScalar> scalars,
                              const TrainMelPreview& images) {
    Bytes summary;
    for (const auto& scalar : scalars) {
        Bytes value;
        bytes_field(value, 1, scalar.tag);
        varint(value, (2 << 3) | 5); // Summary.Value.simple_value, protobuf fixed32.
        little_endian(value, std::bit_cast<std::uint32_t>(static_cast<float>(scalar.value)), 4);
        bytes_field(summary, 1, value);
    }
    image_summary(summary, "slice/mel_org", images.reference);
    image_summary(summary, "slice/mel_gen", images.generated);
    image_summary(summary, "all/mel", images.full_reference);
    auto event = event_header(step);
    bytes_field(event, 5, summary);
    record(event);
}

void TensorBoardEvents::record(const std::string& event) {
    Bytes header, footer;
    little_endian(header, event.size(), 8);
    little_endian(header, record_crc(header), 4);
    little_endian(footer, record_crc(event), 4);
    stream_.write(header.data(), header.size());
    stream_.write(event.data(), event.size());
    stream_.write(footer.data(), footer.size());
    stream_.flush();
}

} // namespace rvc::train
