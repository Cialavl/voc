module voc.audio.wav;
import std;

namespace voc::audio {
namespace {
std::uint16_t le16(const unsigned char* p) {
    return static_cast<std::uint16_t>(p[0] | (p[1] << 8));
}

std::uint32_t le32(const unsigned char* p) {
    return p[0] | (std::uint32_t{p[1]} << 8) | (std::uint32_t{p[2]} << 16) | (std::uint32_t{p[3]} << 24);
}

struct Layout {
    WavHeader header{};
    std::size_t frame_bytes = 0;
    std::streamoff data_offset = 0;
};

bool tag(const unsigned char* p, std::string_view expected) {
    return std::memcmp(p, expected.data(), expected.size()) == 0;
}

Layout parse(std::ifstream& file) {
    file.seekg(0, std::ios::end);
    const auto end = file.tellg();
    file.seekg(0);
    std::array<unsigned char, 12> riff{};
    file.read(reinterpret_cast<char*>(riff.data()), riff.size());
    if (!file || !tag(riff.data(), "RIFF") || !tag(riff.data() + 8, "WAVE"))
        throw std::runtime_error("不是合法的 RIFF/WAVE 文件");

    Layout result{};
    std::uint16_t block_align = 0;
    std::size_t data_bytes = 0;
    bool have_format = false;
    bool have_data = false;
    while (end - file.tellg() >= 8) {
        std::array<unsigned char, 8> chunk{};
        file.read(reinterpret_cast<char*>(chunk.data()), chunk.size());
        if (!file) throw std::runtime_error("无法读取 WAV 块");
        const auto size = le32(chunk.data() + 4);
        const auto body = file.tellg();
        const auto available = static_cast<std::uint64_t>(end - body);
        if (!have_format && tag(chunk.data(), "fmt ")) {
            if (size < 16 || size > available) throw std::runtime_error("WAV fmt 块不完整");
            std::array<unsigned char, 40> fmt{};
            file.read(reinterpret_cast<char*>(fmt.data()), std::min<std::size_t>(size, fmt.size()));
            if (!file) throw std::runtime_error("无法读取 WAV 格式");
            result.header.format = le16(fmt.data());
            result.header.channels = le16(fmt.data() + 2);
            const auto rate = le32(fmt.data() + 4);
            if (!std::in_range<int>(rate)) throw std::runtime_error("WAV 采样率超出范围");
            result.header.sample_rate = static_cast<int>(rate);
            block_align = le16(fmt.data() + 12);
            result.header.bits = le16(fmt.data() + 14);
            if (result.header.format == 0xFFFE) {
                constexpr unsigned char wave_subtype[] = {0,0,0,0,0x10,0,0x80,0,0,0xAA,0,0x38,0x9B,0x71};
                if (size < 40 || le16(fmt.data() + 16) < 22 ||
                    std::memcmp(fmt.data() + 26, wave_subtype, sizeof(wave_subtype)) != 0)
                    throw std::runtime_error("无法识别 WAV 扩展采样格式");
                result.header.channel_mask = le32(fmt.data() + 20);
                result.header.format = le16(fmt.data() + 24);
            }
            have_format = true;
        } else if (!have_data && tag(chunk.data(), "data")) {
            result.data_offset = body;
            data_bytes = static_cast<std::size_t>(std::min<std::uint64_t>(size, available));
            have_data = true;
        }
        if (have_data && have_format) break;
        const auto next = static_cast<std::uint64_t>(size) + (size & 1u);
        if (next > available) break;
        file.seekg(body + static_cast<std::streamoff>(next));
        if (!file) throw std::runtime_error("无法定位 WAV 块");
    }
    if (!have_format || !have_data || result.header.channels == 0 || result.header.sample_rate == 0)
        throw std::runtime_error("WAV 缺少有效的 fmt 或 data 块");

    const auto bits = result.header.bits;
    const bool pcm = result.header.format == 1 && (bits == 8 || bits == 16 || bits == 24 || bits == 32);
    const bool floating = result.header.format == 3 && (bits == 32 || bits == 64);
    if (!pcm && !floating) throw std::runtime_error("不支持的 WAV 采样格式");
    result.frame_bytes = static_cast<std::size_t>(result.header.channels) * (bits / 8);
    if (result.frame_bytes != block_align) throw std::runtime_error("WAV 块对齐与采样格式不符");
    result.header.frames = data_bytes / result.frame_bytes;
    return result;
}

double sample(const unsigned char* p, int bits, bool floating) {
    if (floating) {
        if (bits == 32) return std::bit_cast<float>(le32(p));
        const auto value = le32(p) | (std::uint64_t{le32(p + 4)} << 32);
        return std::bit_cast<double>(value);
    }
    if (bits == 8) return (static_cast<float>(*p) - 128.0f) / 128.0f;
    if (bits == 16) return std::bit_cast<std::int16_t>(le16(p)) / 32768.0;
    if (bits == 24) {
        const auto value = (std::uint32_t{p[0]} << 8) | (std::uint32_t{p[1]} << 16) | (std::uint32_t{p[2]} << 24);
        return (std::bit_cast<std::int32_t>(value) >> 8) / 8388608.0;
    }
    return std::bit_cast<std::int32_t>(le32(p)) / 2147483648.0;
}

std::ifstream open(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("无法读取 WAV 文件");
    return file;
}
enum class ReadMode { Interleaved, Mono, MonoPrecise };

template<ReadMode mode>
WavSamples read(const std::filesystem::path& path) {
    auto file = open(path);
    const auto layout = parse(file);
    const auto header = layout.header;
    constexpr bool interleaved = mode == ReadMode::Interleaved;
    WavSamples result{header, std::vector<float>(header.frames * (interleaved ? header.channels : 1))};
    file.seekg(layout.data_offset);
    if (!file) throw std::runtime_error("无法定位 WAV 音频数据");
    constexpr std::size_t buffer_bytes = 64 * 1024;
    const auto batch = std::max<std::size_t>(1, buffer_bytes / layout.frame_bytes);
    std::vector<unsigned char> buffer(std::min(batch, header.frames) * layout.frame_bytes);
    const auto bytes_per_sample = header.bits / 8;
    for (std::size_t first = 0; first < header.frames; first += batch) {
        const auto frames = std::min(batch, header.frames - first);
        file.read(reinterpret_cast<char*>(buffer.data()), frames * layout.frame_bytes);
        if (!file) throw std::runtime_error("WAV 音频数据不完整");
        const bool floating = header.format == 3;
        if constexpr (interleaved) {
            auto* output = result.samples.data() + first * header.channels;
            for (std::size_t index = 0; index < frames * header.channels; ++index)
                output[index] = static_cast<float>(sample(buffer.data() + index * bytes_per_sample, header.bits, floating));
        } else {
            using Sum = std::conditional_t<mode == ReadMode::MonoPrecise, double, float>;
            for (std::size_t index = 0; index < frames; ++index) {
                const auto* frame = buffer.data() + index * layout.frame_bytes;
                Sum sum = 0;
                for (int channel = 0; channel < header.channels; ++channel)
                    sum += static_cast<Sum>(sample(frame + channel * bytes_per_sample, header.bits, floating));
                result.samples[first + index] = static_cast<float>(sum / header.channels);
            }
        }
    }
    return result;
}

template<class Write>
void write(const std::filesystem::path& path, std::size_t count, int rate, int channels,
           std::uint16_t format, int width, Write emit) {
    const auto align = static_cast<std::int64_t>(channels) * width;
    if (rate <= 0 || channels <= 0 || !std::in_range<std::uint16_t>(align) ||
        !std::in_range<std::uint32_t>(rate * align) || count % channels)
        throw std::invalid_argument("WAV 采样率或声道数无效");
    if (count > (std::numeric_limits<std::uint32_t>::max() - 37ull) / width)
        throw std::length_error("WAV 超出 RIFF 大小限制");
    const auto bytes = static_cast<std::uint32_t>(count * width);
    const auto pad = bytes & 1u;
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("无法写入 WAV 文件");
    const auto put = [&out](auto value) { out.write(reinterpret_cast<const char*>(&value), sizeof(value)); };
    out.write("RIFF", 4);
    put(std::uint32_t{36} + bytes + pad);
    out.write("WAVEfmt ", 8);
    put(std::uint32_t{16});
    put(format);
    put(static_cast<std::uint16_t>(channels));
    put(static_cast<std::uint32_t>(rate));
    put(static_cast<std::uint32_t>(rate * align));
    put(static_cast<std::uint16_t>(align));
    put(static_cast<std::uint16_t>(width * 8));
    out.write("data", 4);
    put(bytes);
    emit(out);
    if (pad) out.put('\0');
    out.close();
    if (!out) throw std::runtime_error("写入 WAV 数据失败");
}

template<class T>
void write_samples(std::ofstream& file, std::span<const T> samples) {
    if (!samples.empty())
        file.write(reinterpret_cast<const char*>(samples.data()), static_cast<std::streamsize>(samples.size_bytes()));
}
} // namespace

bool is_wav_path(const std::filesystem::path& path) {
    auto extension = path.extension().u8string();
    std::ranges::transform(extension, extension.begin(), [](unsigned char c) { return static_cast<char8_t>(std::tolower(c)); });
    return extension == u8".wav" || extension == u8".wave";
}

bool has_wav_header(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    std::array<unsigned char, 12> riff{};
    file.read(reinterpret_cast<char*>(riff.data()), riff.size());
    return file && tag(riff.data(), "RIFF") && tag(riff.data() + 8, "WAVE");
}

WavHeader read_wav_header(const std::filesystem::path& path) {
    auto file = open(path);
    return parse(file).header;
}

WavSamples read_wav_interleaved(const std::filesystem::path& path) { return read<ReadMode::Interleaved>(path); }
WavSamples read_wav_mono(const std::filesystem::path& path) { return read<ReadMode::Mono>(path); }
WavSamples read_wav_mono_precise(const std::filesystem::path& path) { return read<ReadMode::MonoPrecise>(path); }

void write_wav_pcm16(const std::filesystem::path& path, std::span<const std::int16_t> samples,
                     int rate, int channels) {
    write(path, samples.size(), rate, channels, 1, 2, [&](auto& out) { write_samples(out, samples); });
}

void write_wav_pcm16(const std::filesystem::path& path, std::span<const float> samples,
                     int rate, int channels, const std::function<std::int16_t(float)>& quantize) {
    write(path, samples.size(), rate, channels, 1, 2, [&](auto& out) {
        std::array<std::int16_t, 4096> buffer;
        for (std::size_t offset = 0; offset < samples.size(); offset += buffer.size()) {
            const auto count = std::min(buffer.size(), samples.size() - offset);
            for (std::size_t i = 0; i < count; ++i) {
                const auto value = samples[offset + i];
                buffer[i] = quantize ? quantize(value) : std::isfinite(value)
                    ? static_cast<std::int16_t>(std::lrintf(std::clamp(value, -1.0f, 1.0f) * 32767.0f)) : 0;
            }
            write_samples(out, std::span<const std::int16_t>(buffer).first(count));
        }
    });
}

void write_wav_pcm24(const std::filesystem::path& path, std::span<const std::int32_t> samples,
                     int rate, int channels) {
    write(path, samples.size(), rate, channels, 1, 3, [&](auto& out) {
        constexpr std::size_t batch = 4096;
        std::array<unsigned char, batch * 3> buffer;
        for (std::size_t offset = 0; offset < samples.size(); offset += batch) {
            const auto count = std::min(batch, samples.size() - offset);
            for (std::size_t i = 0; i < count; ++i) {
                const auto value = static_cast<std::uint32_t>(samples[offset + i]);
                buffer[i * 3] = static_cast<unsigned char>(value);
                buffer[i * 3 + 1] = static_cast<unsigned char>(value >> 8);
                buffer[i * 3 + 2] = static_cast<unsigned char>(value >> 16);
            }
            write_samples(out, std::span<const unsigned char>(buffer).first(count * 3));
        }
    });
}

void write_wav_float32(const std::filesystem::path& path, std::span<const float> samples,
                       int rate, int channels) {
    write(path, samples.size(), rate, channels, 3, 4, [&](auto& out) { write_samples(out, samples); });
}
} // namespace voc::audio
