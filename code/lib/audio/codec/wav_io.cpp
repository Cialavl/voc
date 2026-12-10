#include "lib/audio/codec/wav_io.h"

#include "lib/foundation/paths/fsutil.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>

namespace voc::vocsp {
namespace {

std::uint16_t le16(const unsigned char* p) {
    return static_cast<std::uint16_t>(p[0] | (p[1] << 8));
}

std::uint32_t le32(const unsigned char* p) {
    return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
           (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24);
}

// WAV 的 fmt 块可能不是标准 16 字节（WAVE_FORMAT_EXTENSIBLE 是 40 字节），按块遍历更稳
struct WavFmt {
    int format = 0;      // 1=PCM, 3=IEEE float, 0xFFFE=extensible
    int channels = 0;
    int sample_rate = 0;
    int bits = 0;
};

} // namespace

AudioBuffer read_wav(const std::string& utf8_path) {
    std::ifstream f(voc::to_path(utf8_path), std::ios::binary);
    if (!f) throw std::runtime_error("无法读取 WAV：" + utf8_path);
    std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (bytes.size() < 44 || std::memcmp(bytes.data(), "RIFF", 4) != 0 || std::memcmp(bytes.data() + 8, "WAVE", 4) != 0)
        throw std::runtime_error("不是合法的 WAV：" + utf8_path);

    WavFmt fmt;
    const unsigned char* data = nullptr;
    std::size_t data_size = 0;

    std::size_t pos = 12;
    while (pos + 8 <= bytes.size()) {
        const char* id = reinterpret_cast<const char*>(bytes.data() + pos);
        const std::uint32_t size = le32(bytes.data() + pos + 4);
        const std::size_t body = pos + 8;
        if (std::memcmp(id, "fmt ", 4) == 0 && body + 16 <= bytes.size()) {
            fmt.format = le16(bytes.data() + body);
            fmt.channels = le16(bytes.data() + body + 2);
            fmt.sample_rate = static_cast<int>(le32(bytes.data() + body + 4));
            fmt.bits = le16(bytes.data() + body + 14);
            if (fmt.format == 0xFFFE && size >= 26 && body + 26 <= bytes.size())
                fmt.format = le16(bytes.data() + body + 24);   // extensible 的真实格式
        } else if (std::memcmp(id, "data", 4) == 0) {
            data = bytes.data() + body;
            data_size = std::min<std::size_t>(size, bytes.size() - body);
        }
        pos = body + size + (size & 1);   // 块按偶数字节对齐
    }

    if (!data || fmt.channels <= 0 || fmt.sample_rate <= 0 || fmt.bits <= 0)
        throw std::runtime_error("WAV 缺少 fmt/data 块：" + utf8_path);
    if (fmt.format != 1 && fmt.format != 3)
        throw std::runtime_error("只支持 PCM / float WAV：" + utf8_path);

    const int bytes_per_sample = fmt.bits / 8;
    const std::size_t frame_bytes = static_cast<std::size_t>(bytes_per_sample) * fmt.channels;
    if (frame_bytes == 0) throw std::runtime_error("WAV 采样格式非法：" + utf8_path);
    const std::size_t frames = data_size / frame_bytes;

    AudioBuffer out;
    out.sample_rate = fmt.sample_rate;
    out.mono.resize(frames);
    const float inv_channels = 1.0f / static_cast<float>(fmt.channels);

    for (std::size_t i = 0; i < frames; ++i) {
        const unsigned char* frame = data + i * frame_bytes;
        float sum = 0.0f;
        for (int c = 0; c < fmt.channels; ++c) {
            const unsigned char* s = frame + static_cast<std::size_t>(c) * bytes_per_sample;
            float v = 0.0f;
            if (fmt.format == 3) {
                if (bytes_per_sample == 4) {
                    float tmp;
                    std::memcpy(&tmp, s, 4);
                    v = tmp;
                } else if (bytes_per_sample == 8) {
                    double tmp;
                    std::memcpy(&tmp, s, 8);
                    v = static_cast<float>(tmp);
                }
            } else if (bytes_per_sample == 2) {
                v = static_cast<float>(static_cast<std::int16_t>(le16(s))) / 32768.0f;
            } else if (bytes_per_sample == 3) {
                std::int32_t tmp = static_cast<std::int32_t>(s[0] | (s[1] << 8) | (s[2] << 16));
                if (tmp & 0x00800000) tmp |= static_cast<std::int32_t>(0xFF000000);
                v = static_cast<float>(tmp) / 8388608.0f;
            } else if (bytes_per_sample == 4) {
                v = static_cast<float>(static_cast<std::int32_t>(le32(s))) / 2147483648.0f;
            }
            sum += v;
        }
        out.mono[i] = sum * inv_channels;
    }
    return out;
}

void write_wav(const std::string& utf8_path, const std::vector<float>& mono, int sample_rate) {
    std::ofstream f(voc::to_path(utf8_path), std::ios::binary);
    if (!f) throw std::runtime_error("无法写入 WAV：" + utf8_path);

    const auto data_bytes = static_cast<std::uint32_t>(mono.size() * 2);
    auto put32 = [&](std::uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
    auto put16 = [&](std::uint16_t v) { f.write(reinterpret_cast<const char*>(&v), 2); };

    f.write("RIFF", 4);
    put32(36 + data_bytes);
    f.write("WAVE", 4);
    f.write("fmt ", 4);
    put32(16);
    put16(1);
    put16(1);
    put32(static_cast<std::uint32_t>(sample_rate));
    put32(static_cast<std::uint32_t>(sample_rate * 2));
    put16(2);
    put16(16);
    f.write("data", 4);
    put32(data_bytes);

    std::vector<std::int16_t> pcm(mono.size());
    for (std::size_t i = 0; i < mono.size(); ++i)
        pcm[i] = static_cast<std::int16_t>(std::lrintf(std::clamp(mono[i], -1.0f, 1.0f) * 32767.0f));
    f.write(reinterpret_cast<const char*>(pcm.data()), static_cast<std::streamsize>(pcm.size()) * 2);
}

void resample_sinc(AudioBuffer& buffer, int target_rate) {
    if (buffer.sample_rate == target_rate || buffer.empty() || buffer.sample_rate <= 0) {
        buffer.sample_rate = target_rate;
        return;
    }
    const double ratio = static_cast<double>(buffer.sample_rate) / target_rate;
    const auto out_count = static_cast<std::size_t>(static_cast<double>(buffer.mono.size()) / ratio);
    if (out_count == 0) {
        buffer.mono.clear();
        buffer.sample_rate = target_rate;
        return;
    }

    // 16 抽头窗口 sinc，截止频率取目标奈奎斯特的 0.95，降采样时相当于前置低通
    constexpr int kTaps = 16;
    constexpr double kCutoff = 0.95;
    std::vector<float> out(out_count);
    const auto in_last = static_cast<double>(buffer.mono.size() - 1);
    for (std::size_t i = 0; i < out_count; ++i) {
        const double center = static_cast<double>(i) * ratio;
        const auto base = static_cast<long long>(std::floor(center));
        double acc = 0.0;
        double weight_sum = 0.0;
        for (int t = -kTaps + 1; t <= kTaps; ++t) {
            const long long index = base + t;
            if (index < 0 || index > static_cast<long long>(in_last)) continue;
            const double distance = center - static_cast<double>(index);
            const double x = distance * std::min(1.0, kCutoff);
            const double sinc = std::abs(x) < 1e-9 ? 1.0 : std::sin(3.14159265358979 * x) / (3.14159265358979 * x);
            const double window = 0.5 + 0.5 * std::cos(3.14159265358979 * distance / static_cast<double>(kTaps));
            const double weight = sinc * window;
            acc += weight * static_cast<double>(buffer.mono[static_cast<std::size_t>(index)]);
            weight_sum += weight;
        }
        out[i] = weight_sum > 0.0 ? static_cast<float>(acc / weight_sum) : 0.0f;
    }
    buffer.mono = std::move(out);
    buffer.sample_rate = target_rate;
}

void resample_linear(AudioBuffer& buffer, int target_rate) {
    if (buffer.sample_rate == target_rate || buffer.empty() || buffer.sample_rate <= 0) {
        buffer.sample_rate = target_rate;
        return;
    }
    const double ratio = static_cast<double>(buffer.sample_rate) / target_rate;
    const auto out_count = static_cast<std::size_t>(static_cast<double>(buffer.mono.size()) / ratio);
    std::vector<float> out(out_count);
    const double last = static_cast<double>(buffer.mono.size() - 1);
    for (std::size_t i = 0; i < out_count; ++i) {
        const double src = static_cast<double>(i) * ratio;
        const auto i0 = static_cast<std::size_t>(src);
        const auto i1 = std::min(i0 + 1, buffer.mono.size() - 1);
        const double frac = std::min(src - static_cast<double>(i0), last - static_cast<double>(i0));
        out[i] = static_cast<float>(buffer.mono[i0] * (1.0 - frac) + buffer.mono[i1] * frac);
    }
    buffer.mono = std::move(out);
    buffer.sample_rate = target_rate;
}

} // namespace voc::vocsp
