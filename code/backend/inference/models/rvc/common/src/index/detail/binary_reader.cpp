module;
#include <cstring>

module rvc.index.binary_reader;
import std;

namespace rvc::index::detail {

LittleEndianReader::LittleEndianReader(std::vector<std::uint8_t> bytes, std::string source)
    : bytes_(std::move(bytes)), source_(std::move(source)) {}

void LittleEndianReader::fail(std::string message) {
    if (!error_.empty()) {
        return;  // 保留第一个错误（后面都是它的连锁反应）
    }
    error_ = std::format("{}: {} (offset {})", source_, message, offset_);
}

std::span<const std::uint8_t> LittleEndianReader::take(std::size_t count) {
    if (!ok()) {
        return {};
    }
    if (count > remaining()) {
        fail(std::format("unexpected end of file: need {} more bytes, only {} left", count,
                         remaining()));
        return {};
    }
    const auto view = std::span<const std::uint8_t>(bytes_).subspan(offset_, count);
    offset_ += count;
    return view;
}

std::uint8_t LittleEndianReader::read_u8() {
    const auto bytes = take(1);
    return bytes.empty() ? std::uint8_t{0} : bytes[0];
}

std::int32_t LittleEndianReader::read_i32() {
    const auto bytes = take(4);
    if (bytes.size() != 4) {
        return 0;
    }
    std::uint32_t value = 0;
    std::memcpy(&value, bytes.data(), sizeof(value));
    return static_cast<std::int32_t>(value);
}

std::int64_t LittleEndianReader::read_i64() {
    const auto bytes = take(8);
    if (bytes.size() != 8) {
        return 0;
    }
    std::uint64_t value = 0;
    std::memcpy(&value, bytes.data(), sizeof(value));
    return static_cast<std::int64_t>(value);
}

float LittleEndianReader::read_f32() {
    const auto bytes = take(4);
    if (bytes.size() != 4) {
        return 0.0F;
    }
    std::uint32_t bits = 0;
    std::memcpy(&bits, bytes.data(), sizeof(bits));
    float value = 0.0F;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

std::string LittleEndianReader::read_fourcc() {
    const auto bytes = take(4);
    if (bytes.size() != 4) {
        return {};
    }
    return std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

std::span<const std::uint8_t> LittleEndianReader::read_bytes(std::size_t count) {
    return take(count);
}

std::size_t LittleEndianReader::read_count(std::string_view what, std::size_t element_size) {
    const std::int64_t signed_count = read_i64();
    if (!ok()) {
        return 0;
    }
    if (signed_count < 0) {
        fail(std::format("negative {} count {}", what, signed_count));
        return 0;
    }
    const auto count = static_cast<std::size_t>(signed_count);
    // faiss 的 READVECTOR 同样只按剩余字节做上限保护；这里提前检查，
    // 避免坏文件触发超大 vector 分配。
    if (element_size != 0 && count > remaining() / element_size) {
        fail(std::format("{} count {} does not fit in remaining {} bytes", what, count, remaining()));
        return 0;
    }
    return count;
}

void LittleEndianReader::skip(std::size_t count) {
    (void)take(count);
}

std::string printable_fourcc(std::string_view fourcc) {
    std::string text;
    text.reserve(fourcc.size());
    for (const char ch : fourcc) {
        const auto byte = static_cast<unsigned char>(ch);
        text.push_back(byte >= 0x20 && byte < 0x7F ? ch : '?');
    }
    return text;
}

}  // namespace rvc::index::detail
