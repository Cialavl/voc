#include "pipeline/audio_resample.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/log.hpp"
#include "core/audio_decode.hpp"
#include "gsv/tts.h"
#include "core/paths.hpp"
#include "core/utf8.hpp"

namespace gsv::pipeline {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr int64_t kChunk = 4096;   // 每次处理的输出采样数
constexpr double kKaiserBeta = 14.0;
constexpr double kHalfWidthSamples = 24.0;  // 窗半宽（源域采样数）
constexpr double kRolloff = 0.97;

torch::Tensor kSinc(const torch::Tensor& z) {
    auto absz = z.abs();
    auto safe = z.clone();
    safe.masked_fill_(absz < 1e-8, 1.0);
    auto value = torch::sin(kPi * safe) / (kPi * safe);
    return torch::where(absz < 1e-8, torch::ones_like(z), value);
}

}  // namespace

torch::Tensor resample_torchaudio(const torch::Tensor& wav, std::int64_t src_sr, std::int64_t dst_sr) {
    if (wav.dim() != 2 || wav.size(0) != 1) {
        throw std::invalid_argument("resample_torchaudio: 期望 [1,N] 单声道");
    }
    if (src_sr == dst_sr) {
        return wav.clone();
    }
    const std::int64_t gcd = std::gcd(src_sr, dst_sr);
    const std::int64_t orig = src_sr / gcd;
    const std::int64_t new_freq = dst_sr / gcd;
    constexpr double kLowpassWidth = 6.0;
    constexpr double kRolloff = 0.99;
    const double base_freq = static_cast<double>(std::min(orig, new_freq)) * kRolloff;
    const auto width = static_cast<std::int64_t>(std::ceil(kLowpassWidth * static_cast<double>(orig) / base_freq));

    // torchaudio's default Resample uses a double tap grid, but divides
    // integer phase indices in float32 before adding the grid.
    auto idx = torch::arange(-width, width + orig, torch::TensorOptions().dtype(torch::kFloat64))
                   .reshape({1, 1, -1}) /
               static_cast<double>(orig);
    auto t = torch::arange(0, -new_freq, -1).reshape({new_freq, 1, 1}) / new_freq +
             idx;
    t = t * base_freq;
    t = t.clamp(-kLowpassWidth, kLowpassWidth);
    auto window = torch::pow(torch::cos(t * kPi / kLowpassWidth / 2.0), 2.0);
    t = t * kPi;
    auto kernels = torch::where(t == 0.0, torch::ones_like(t), torch::sin(t) / t) *
                   (window * (base_freq / static_cast<double>(orig)));
    kernels = kernels.to(torch::kFloat32).contiguous();  // [new_freq, 1, width+orig]

    auto wave = wav.to(torch::kFloat32).contiguous();
    const std::int64_t length = wave.size(1);
    auto padded = torch::nn::functional::pad(
        wave, torch::nn::functional::PadFuncOptions({width, width + orig}));
    auto resampled = torch::conv1d(padded.unsqueeze(1), kernels, {}, /*stride=*/orig);  // [1,new_freq,Lout]
    resampled = resampled.transpose(1, 2).reshape({1, -1});
    const auto target = static_cast<std::int64_t>(
        std::ceil(static_cast<double>(new_freq) * static_cast<double>(length) / static_cast<double>(orig)));
    if (resampled.size(1) > target) {
        resampled = resampled.slice(1, 0, target);
    }
    return resampled.contiguous();
}

torch::Tensor resample_audio(const torch::Tensor& wav, std::int64_t src_sr, std::int64_t dst_sr) {
    if (wav.dim() != 2 || wav.size(0) != 1) {
        throw std::invalid_argument("resample_audio: 期望 [1,N] 单声道");
    }
    if (src_sr <= 0 || dst_sr <= 0) {
        throw std::invalid_argument("resample_audio: 采样率必须为正");
    }
    if (src_sr == dst_sr) {
        return wav.clone();
    }
    auto x = wav.to(torch::kFloat32).contiguous();
    const int64_t n_in = x.size(1);
    const double ratio = static_cast<double>(dst_sr) / static_cast<double>(src_sr);  // dst/src
    const int64_t n_out = static_cast<int64_t>(std::ceil(static_cast<double>(n_in) * ratio));
    if (n_out <= 0) {
        return torch::zeros({1, 0}, x.options());
    }
    const double cutoff = std::min(1.0, ratio) * kRolloff;  // 相对源 Nyquist
    const double width = kHalfWidthSamples * std::max(1.0, 1.0 / ratio);
    const int64_t half = static_cast<int64_t>(std::ceil(width));
    const int64_t taps = 2 * half + 1;
    // kaiser 窗归一化分母：I0(beta)
    const auto beta = static_cast<float>(kKaiserBeta);
    const auto window_j = torch::arange(-half, half + 1, torch::TensorOptions().dtype(torch::kFloat32));

    std::vector<torch::Tensor> outputs;
    outputs.reserve(static_cast<std::size_t>(n_out / kChunk + 1));
    for (int64_t start = 0; start < n_out; start += kChunk) {
        const int64_t len = std::min(kChunk, n_out - start);
        auto out_index = torch::arange(start, start + len, torch::TensorOptions().dtype(torch::kFloat32));
        auto pos = out_index / static_cast<float>(ratio);            // 源域位置
        auto base = torch::floor(pos);                               // [len]
        auto frac = pos - base;                                      // [len]
        auto x_arg = window_j.unsqueeze(0) - frac.unsqueeze(1);      // [len, taps] 相对源采样距离
        auto h = kSinc(x_arg * static_cast<float>(cutoff));
        auto w_arg = x_arg / static_cast<float>(width);
        auto clamped = torch::clamp(1.0 - w_arg * w_arg, 0.0, 1.0);
        auto kaiser = torch::special::i0(beta * torch::sqrt(clamped)) / torch::special::i0(torch::tensor(beta));
        h = h * kaiser;
        h = h / h.sum(1, /*keepdim=*/true).clamp_min(1e-12);
        auto idx = (base.unsqueeze(1) + window_j.unsqueeze(0)).to(torch::kLong).clamp(0, n_in - 1).contiguous();
        auto gathered = x.index_select(1, idx.reshape({-1})).reshape({len, taps});
        outputs.push_back((gathered * h).sum(1));
    }
    return torch::cat(outputs).unsqueeze(0).contiguous();
}

// ============================================================================
// resampy "kaiser_best" 多相插值（官方 TTS_infer_pack/TTS.py:49-114 的 C++ 移植）
//
// 官方 Python 语义（float32，逐行对应）：
//   ratio = dst/src; scale = min(1, ratio); n_out = int(n_orig*ratio)
//   interp_win = resampy kaiser_best half_window.astype(float32)
//   interp_delta = diff(interp_win, append=interp_win[-1:])
//   if ratio < 1: interp_win *= ratio; interp_delta *= ratio
//   index_step = int(scale * precision)
//   t = arange(n_out, float32) / ratio
//   n = floor(t); frac = scale*(t - n); index_frac = frac*precision;
//   offset = floor(index_frac); eta = index_frac - offset;
//   max_taps = ceil(nwin/index_step)
//   left  tap ii: win[offset + ii*index_step] + eta*delta[...] × x[n - ii]      (ii < min(n+1, (nwin-offset)//index_step))
//   right tap ii: 用 frac_r = scale - frac 的 offset/eta，× x[n + ii + 1]        (ii < min(n_orig-n-1, ...))
//   out = sum(left) + sum(right)
// 本实现用 double 累加后一次转 float32（比 Python 的 float32 归约略精确，误差 ~1e-7 量级）。
// ============================================================================
namespace {

struct ResampyTable {
    bool available = false;
    int64_t precision = 0;          // = resampy get_filter 的 num_table（kaiser_best = 8192）
    std::vector<float> window;      // half_window（右半窗），float32
    std::vector<float> delta;       // diff(window, append=window[-1])，float32
};

std::uint32_t read_u32_le(const unsigned char* p) {
    return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
           (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24);
}

std::int32_t read_i32_le(const unsigned char* p) { return static_cast<std::int32_t>(read_u32_le(p)); }

const ResampyTable& resampy_table() {
    static const ResampyTable table = []() {
        ResampyTable result;
        std::filesystem::path path;
        if (const char* env = std::getenv("GSV_RESAMPY_FILTER"); env != nullptr && env[0] != '\0') {
            path = gsv::utf8::to_path(env);
        } else {
            path = gsv::core::project_root() / "out" / "models" / "resampy_kaiser_best.bin";
        }
        std::ifstream in(path, std::ios::binary);
        if (!in) {
            gsv::log::warn("resampy kaiser_best 滤波表缺失（{}）：16k 参考音回退 torchaudio 口径（与官方 resampy 不同）；"
                           "可用 tools/py/export_resampy_filter.py 生成",
                           gsv::utf8::to_utf8(path));
            return result;
        }
        std::vector<unsigned char> bytes;
        in.seekg(0, std::ios::end);
        const std::streamoff size = in.tellg();
        in.seekg(0, std::ios::beg);
        if (size < 16) {
            gsv::log::warn("resampy 滤波表过小（{} 字节），忽略: {}", static_cast<long long>(size),
                           gsv::utf8::to_utf8(path));
            return result;
        }
        bytes.resize(static_cast<std::size_t>(size));
        in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        if (!in) {
            gsv::log::warn("resampy 滤波表读取失败: {}", gsv::utf8::to_utf8(path));
            return result;
        }
        if (std::memcmp(bytes.data(), "RSMP", 4) != 0) {
            gsv::log::warn("resampy 滤波表 magic 不符（期望 RSMP）: {}", gsv::utf8::to_utf8(path));
            return result;
        }
        const std::uint32_t version = read_u32_le(bytes.data() + 4);
        const std::int32_t precision = read_i32_le(bytes.data() + 8);
        const std::int32_t count = read_i32_le(bytes.data() + 12);
        const std::size_t expected = 16u + static_cast<std::size_t>(count) * sizeof(float);
        if (version != 1 || precision <= 0 || count <= 0 || bytes.size() != expected) {
            gsv::log::warn("resampy 滤波表头非法（version={} precision={} count={} bytes={}），忽略: {}", version,
                           precision, count, static_cast<unsigned long long>(bytes.size()), gsv::utf8::to_utf8(path));
            return result;
        }
        result.precision = precision;
        result.window.resize(static_cast<std::size_t>(count));
        std::memcpy(result.window.data(), bytes.data() + 16, static_cast<std::size_t>(count) * sizeof(float));
        result.delta.resize(static_cast<std::size_t>(count));
        for (std::size_t i = 0; i + 1 < result.window.size(); ++i) {
            result.delta[i] = result.window[i + 1] - result.window[i];
        }
        result.delta.back() = 0.0F;  // torch.diff(append=last) => 最后一项 0
        result.available = true;
        gsv::log::info("resampy kaiser_best 滤波表: {}（count={} precision={}）", gsv::utf8::to_utf8(path), count,
                       precision);
        return result;
    }();
    return table;
}

}  // namespace

bool resampy_kaiser_best_available() { return resampy_table().available; }

torch::Tensor resample_resampy_kaiser_best(const torch::Tensor& wav, std::int64_t src_sr, std::int64_t dst_sr) {
    if (wav.dim() != 2 || wav.size(0) != 1) {
        throw std::invalid_argument("resample_resampy_kaiser_best: 期望 [1,N] 单声道");
    }
    if (src_sr <= 0 || dst_sr <= 0) {
        throw std::invalid_argument("resample_resampy_kaiser_best: 采样率必须为正");
    }
    if (src_sr == dst_sr) {
        return wav.clone();  // 官方 TTS.py:62-63
    }
    const ResampyTable& table = resampy_table();
    if (!table.available) {
        return resample_torchaudio(wav, src_sr, dst_sr);
    }

    auto x = wav.to(torch::kFloat32).contiguous();
    const std::int64_t n_orig = x.size(1);
    const double ratio_d = static_cast<double>(dst_sr) / static_cast<double>(src_sr);
    const std::int64_t n_out = static_cast<std::int64_t>(static_cast<double>(n_orig) * ratio_d);
    if (n_out <= 0) {
        return torch::zeros({1, 0}, x.options());
    }
    const double scale_d = std::min(1.0, ratio_d);
    const float ratio = static_cast<float>(ratio_d);
    const float scale = static_cast<float>(scale_d);
    const std::int64_t num_table = table.precision;
    const std::int64_t index_step = static_cast<std::int64_t>(scale_d * static_cast<double>(num_table));
    if (index_step <= 0) {
        throw std::runtime_error("resampy: index_step 非正（采样率比异常）");
    }
    const std::int64_t nwin = static_cast<std::int64_t>(table.window.size());
    const std::int64_t max_taps = (nwin + index_step - 1) / index_step;

    // Python: ratio < 1 时 interp_win / interp_delta 各乘 ratio（float32）
    std::vector<float> window_scaled;
    std::vector<float> delta_scaled;
    const float* win = table.window.data();
    const float* dlt = table.delta.data();
    if (ratio_d < 1.0) {
        window_scaled.resize(table.window.size());
        delta_scaled.resize(table.delta.size());
        for (std::size_t i = 0; i < table.window.size(); ++i) {
            window_scaled[i] = table.window[i] * ratio;
            delta_scaled[i] = table.delta[i] * ratio;
        }
        win = window_scaled.data();
        dlt = delta_scaled.data();
    }

    auto result = torch::empty({1, n_out}, x.options());
    float* dst = result.data_ptr<float>();
    const float* src = x.data_ptr<float>();
    constexpr std::int64_t kChunk = 4096;
    for (std::int64_t begin = 0; begin < n_out; begin += kChunk) {
        const std::int64_t chunk = std::min(kChunk, n_out - begin);
        for (std::int64_t c = 0; c < chunk; ++c) {
            const std::int64_t out_index = begin + c;
            const float t = static_cast<float>(static_cast<float>(out_index) / ratio);
            const std::int64_t n = static_cast<std::int64_t>(std::floor(t));
            const float frac = scale * (t - static_cast<float>(n));
            const float index_frac = frac * static_cast<float>(num_table);
            const std::int64_t offset = static_cast<std::int64_t>(std::floor(index_frac));
            const float eta = index_frac - static_cast<float>(offset);
            const std::int64_t lmax = std::min<std::int64_t>(n + 1, (nwin - offset) / index_step);
            double left_sum = 0.0;
            for (std::int64_t ii = 0; ii < lmax && ii < max_taps; ++ii) {
                const std::int64_t li = std::clamp<std::int64_t>(offset + ii * index_step, 0, nwin - 1);
                const float lw = win[li] + eta * dlt[li];
                const std::int64_t left_idx = std::clamp<std::int64_t>(n - ii, 0, n_orig - 1);
                left_sum += static_cast<double>(lw) * static_cast<double>(src[left_idx]);
            }
            const float frac_r = scale - frac;
            const float index_frac_r = frac_r * static_cast<float>(num_table);
            const std::int64_t offset_r = static_cast<std::int64_t>(std::floor(index_frac_r));
            const float eta_r = index_frac_r - static_cast<float>(offset_r);
            const std::int64_t rmax = std::min<std::int64_t>(n_orig - n - 1, (nwin - offset_r) / index_step);
            double right_sum = 0.0;
            for (std::int64_t ii = 0; ii < rmax && ii < max_taps; ++ii) {
                const std::int64_t ri = std::clamp<std::int64_t>(offset_r + ii * index_step, 0, nwin - 1);
                const float rw = win[ri] + eta_r * dlt[ri];
                const std::int64_t right_idx = std::clamp<std::int64_t>(n + ii + 1, 0, n_orig - 1);
                right_sum += static_cast<double>(rw) * static_cast<double>(src[right_idx]);
            }
            dst[out_index] = static_cast<float>(left_sum + right_sum);
        }
    }
    return result.contiguous();
}

torch::Tensor resample_reference_16k(const torch::Tensor& wav, std::int64_t src_sr) {
    return resample_resampy_kaiser_best(wav, src_sr, 16000);
}

void validate_reference_length(std::int64_t frames_16k) {
    if (frames_16k < 48000 || frames_16k > 160000)
        throw std::runtime_error("参考音频在3~10秒范围外，请更换！16 kHz 采样数应为 48000~160000，当前 " +
                                 std::to_string(frames_16k));
}

}  // namespace gsv::pipeline

namespace gsv {
Status validate_reference_audio(const std::string& path) {
    try {
        const auto audio = core::decode_audio(utf8::to_path(path));
        std::int64_t frames = static_cast<std::int64_t>(audio.samples.size());
        if (audio.sample_rate <= 0) throw std::runtime_error("参考音频采样率无效");
        if (audio.sample_rate != 16000) {
            const double ratio = 16000.0 / audio.sample_rate;
            frames = pipeline::resampy_kaiser_best_available()
                ? static_cast<std::int64_t>(frames * ratio)
                : static_cast<std::int64_t>(std::ceil(16000.0 * frames / audio.sample_rate));
        }
        pipeline::validate_reference_length(frames);
        return {.ok = true};
    } catch (const std::exception& error) {
        return {.error = error.what()};
    }
}
}  // namespace gsv
