#include "rvc/train/dataset.hpp"
#include "rvc/models/dml/ort_dml.hpp"
#include "rvc/models/dml/dml_assets.hpp"

#include "rvc/core/audio.hpp"
#include "rvc/core/utf8_path.hpp"
#include "rvc/io/checkpoint.hpp"
#include "rvc/models/hubert.hpp"
#include "rvc/models/rmvpe.hpp"
#include "rvc/models/pm.hpp"
#include "rvc/train/features.hpp"
#include "rvc/train/official_dataset.hpp"

#include <boost/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <format>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace rvc::train {
namespace {

using torch::Tensor;

namespace json = boost::json;

/// 日志级别：0=error, 1=warn, 2=info, 3=verbose。
constexpr int kLogError = 0;
constexpr int kLogWarn = 1;
constexpr int kLogInfo = 2;
constexpr int kLogVerbose = 3;

constexpr std::array<char, 8> kFeatureMagic{'R', 'V', 'C', 'F', 'E', 'A', 'T', '1'};
constexpr uint32_t kFeatureFormatVersion = 1;
constexpr uint8_t kTensorDtypeFloat32 = 0;
constexpr uint8_t kTensorDtypeInt64 = 1;
constexpr uint8_t kMaxTensorRank = 8;
constexpr uint16_t kMaxTensorNameLength = 256;

// 注意：mel 维度不再固定——按采样率取 training_mel_params_for_sample_rate() 的 n_mels
// （32k=80 / 40k=125 / 48k=128，官方 configs 的 n_mel_channels）。见下面的 compute_log_mel。

/// 归一化文件路径 → UTF-8 字符串（Windows 上 path::string() 是 ANSI 代码页，不能直接进日志/JSON）。
std::string to_utf8(const std::filesystem::path& path) {
    const auto text = path.u8string();
    return std::string(reinterpret_cast<const char*>(text.data()), text.size());
}

void emit_log(const DatasetLog& log, int level, std::string message) {
    if (!log) {
        return;
    }
    try {
        log(level, message);
    } catch (...) {
        // 日志回调异常不应中断数据构建。
    }
}

// ============================================================================
// 音频
// ============================================================================

/// 解码输入、转单声道并重采样到训练采样率。
std::expected<Tensor, std::string> load_audio_at(const std::string& utf8_path, int sample_rate) {
    auto audio = rvc::core::load_audio(rvc::core::utf8_path(utf8_path));
    if (!audio) {
        return std::unexpected(std::string{"加载音频失败："} + audio.error());
    }
    Tensor samples = audio->samples;
    if (audio->sample_rate != sample_rate) {
        auto converted = rvc::core::resample(*audio, sample_rate);
        if (!converted) {
            return std::unexpected(std::string{"重采样失败："} + converted.error());
        }
        samples = converted->samples;
    }
    return samples.to(torch::kFloat32).contiguous();
}

std::expected<Tensor, std::string> resample_tensor(const Tensor& samples, int from_rate,
                                                   int to_rate) {
    if (from_rate == to_rate) {
        return samples.to(torch::kFloat32).contiguous();
    }
    rvc::core::Audio audio;
    audio.sample_rate = from_rate;
    audio.samples = samples.to(torch::kFloat32).contiguous();
    auto converted = rvc::core::resample(audio, to_rate);
    if (!converted) {
        return std::unexpected(std::string{"重采样失败："} + converted.error());
    }
    return converted->samples.to(torch::kFloat32).contiguous();
}

// ============================================================================
// RVC preprocess.py 预处理：48Hz 5 阶 Butterworth 高通 + 峰值归一化
//
// 依据 RVC infer/lib/train/preprocess.py（本仓库 train/preprocess.py）：
//   bh, ah = scipy.signal.butter(N=5, Wn=48, btype="high", fs=sr)    # 在目标采样率上
//   audio  = scipy.signal.lfilter(bh, ah, audio)                      # 单向 IIR，零初始状态
//   tmp_audio = (tmp_audio / peak * (0.9 * 0.75)) + (1 - 0.75) * tmp_audio
//   peak 非 finite / <= 0 / > 2.5 时丢弃该段（norm_write 返回 False）。
//
// 系数由 scipy.signal.butter(5, 48, btype="high", fs=sr) 离线生成（17 位小数），
// 运行时不需要 scipy（与 core/audio.cpp 内嵌 16k 高通系数的做法一致）；
// 生成/校验脚本：code/tools/ref/dump_dataset_preprocess_ref.py。
// ============================================================================

struct ButterCoefficients {
    std::array<double, 6> b;
    std::array<double, 6> a;
};

constexpr double kPreprocessHighpassHz = 48.0;
constexpr double kPreprocessMaxPeak = 2.5;     // norm_write: peak > 2.5 丢弃
constexpr double kPreprocessTargetPeak = 0.9;  // preprocess.py: self.max
constexpr double kPreprocessAlpha = 0.75;      // preprocess.py: self.alpha

constexpr std::array<int, 6> kButterSampleRates{16000, 24000, 32000, 40000, 44100, 48000};
constexpr std::array<ButterCoefficients, 6> kButterCoefficients{{
    // 16000 Hz
    {{0.96996064518384473, -4.8498032259192234, 9.6996064518384468, -9.6996064518384468,
      4.8498032259192234, -0.96996064518384473},
     {1.0, -4.9390018191683636, 9.757863526739543, -9.6395448494134577, 4.7615067973562093,
      -0.94082365320546057}},
    // 24000 Hz
    {{0.97987234095114739, -4.8993617047557372, 9.7987234095114744, -9.7987234095114744,
      4.8993617047557372, -0.97987234095114739},
     {1.0, -4.9593344485332675, 9.8381634112733352, -9.758473201970471, 4.8397940440985598,
      -0.96014980456108145}},
    // 32000 Hz
    {{0.98486600672857516, -4.9243300336428755, 9.8486600672857509, -9.8486600672857509,
      4.9243300336428755, -0.98486600672857516},
     {1.0, -4.9695008107833516, 9.8784678260127539, -9.8183942456277382, 4.8793882816810656,
      -0.96996105120948961}},
    // 40000 Hz
    {{0.98787439035885904, -4.9393719517942953, 9.8787439035885907, -9.8787439035885907,
      4.9393719517942953, -0.98787439035885904},
     {1.0, -4.9756006391409224, 9.9026999560627988, -9.8544937954619023, 4.9032902896909878,
      -0.97589581112688828}},
    // 44100 Hz
    {{0.98899549341382575, -4.9449774670691289, 9.8899549341382578, -9.8899549341382578,
      4.9449774670691289, -0.98899549341382575},
     {1.0, -4.9778690577333462, 9.9117209225589047, -9.8679467508876169, 4.9122069720697112,
      -0.97811208599285726}},
    // 48000 Hz
    {{0.98988507539102777, -4.9494253769551388, 9.8988507539102777, -9.8988507539102777,
      4.9494253769551388, -0.98988507539102777},
     {1.0, -4.9796671949900713, 9.9188753381375427, -9.8786215487796234, 4.9192858681237457,
      -0.97987246248190063}},
}};

/// 查找该采样率的 scipy butter 高通系数；不支持时返回 nullptr。
const ButterCoefficients* find_butter_highpass(int sample_rate) {
    for (size_t index = 0; index < kButterSampleRates.size(); ++index) {
        if (kButterSampleRates[index] == sample_rate) {
            return &kButterCoefficients[index];
        }
    }
    return nullptr;
}

/// scipy.signal.lfilter 默认零初始状态、direct form II transposed 的单向 IIR。
void highpass_filter_48hz(std::vector<double>& samples, const ButterCoefficients& coefficients) {
    constexpr size_t kOrder = 5;
    std::array<double, kOrder> state{};
    for (double& sample : samples) {
        const double input = sample;
        const double output = coefficients.b[0] * input + state[0];
        for (size_t index = 0; index + 1 < kOrder; ++index) {
            state[index] =
                coefficients.b[index + 1] * input - coefficients.a[index + 1] * output +
                state[index + 1];
        }
        state[kOrder - 1] = coefficients.b[kOrder] * input - coefficients.a[kOrder] * output;
        sample = output;
    }
}

/// RVC preprocess.py::norm_write 的峰值归一化（float64 计算；返回错误表示该段应丢弃）。
std::expected<void, std::string> normalize_peak(std::vector<double>& samples) {
    double peak = 0.0;
    for (const double value : samples) {
        peak = std::max(peak, std::abs(value));
    }
    if (!std::isfinite(peak) || peak <= 0.0 || peak > kPreprocessMaxPeak) {
        return std::unexpected(std::format(
            "峰值归一化拒绝：peak={:.6g}（RVC norm_write 要求 finite / >0 / <= {}，否则丢弃该段）",
            peak, kPreprocessMaxPeak));
    }
    const double scaled_peak = kPreprocessTargetPeak * kPreprocessAlpha;
    const double keep = 1.0 - kPreprocessAlpha;
    for (double& value : samples) {
        value = (value / peak) * scaled_peak + keep * value;
    }
    return {};
}

/// RVC 预处理（整段）：高通 → 峰值归一化；两个开关都关时原样返回（与旧行为逐位一致）。
std::expected<Tensor, std::string> apply_rvc_preprocess(const Tensor& samples, int sample_rate,
                                                        bool highpass, bool normalize) {
    const Tensor input = samples.detach().to(torch::kCPU).to(torch::kFloat32).contiguous();
    if (!highpass && !normalize) {
        return input;
    }
    const float* raw = input.data_ptr<float>();
    std::vector<double> work(raw, raw + input.numel());  // float32 → float64 精确
    if (highpass) {
        const ButterCoefficients* coefficients = find_butter_highpass(sample_rate);
        if (coefficients == nullptr) {
            return std::unexpected(std::format(
                "48Hz 5 阶 Butterworth 高通系数未内置 sample_rate={}（支持 16000/24000/32000/"
                "40000/44100/48000；其它采样率请设 highpass=false，或用 "
                "code/tools/ref/dump_dataset_preprocess_ref.py 生成系数后加入 dataset.cpp）",
                sample_rate));
        }
        highpass_filter_48hz(work, *coefficients);
    }
    if (normalize) {
        auto normalized = normalize_peak(work);
        if (!normalized) {
            return std::unexpected(normalized.error());
        }
    }
    return torch::from_blob(work.data(), {static_cast<int64_t>(work.size())},
                            torch::TensorOptions().dtype(torch::kFloat64))
        .to(torch::kFloat32)
        .contiguous();
}

/// 段音频 RMS（float64 累加）。
double compute_rms(const Tensor& samples) {
    const Tensor values = samples.detach().to(torch::kCPU).to(torch::kFloat64);
    return std::sqrt(values.pow(2).mean().item<double>());
}

struct Segment {
    int64_t start = 0;
    int64_t length = 0;
};

/// 10ms RMS 能量在低能量点切段：
///   - 剩余不足 min_len 丢弃；剩余 <= max_len 直接作为最后一段；
///   - 否则在 [start+min_len, start+max_len) 里找 RMS 最低的 10ms 帧，从该帧末尾切开。
std::vector<Segment> split_segments(const Tensor& samples, int sample_rate, double min_seconds,
                                    double max_seconds, int64_t* dropped_samples) {
    std::vector<Segment> segments;
    const int64_t total = samples.numel();
    if (dropped_samples != nullptr) {
        *dropped_samples = 0;
    }
    const int64_t frame = std::max<int64_t>(1, sample_rate / 100);
    const int64_t min_len =
        std::max<int64_t>(frame, static_cast<int64_t>(std::llround(min_seconds * sample_rate)));
    const int64_t max_len =
        std::max<int64_t>(min_len, static_cast<int64_t>(std::llround(max_seconds * sample_rate)));
    if (total < min_len) {
        if (dropped_samples != nullptr) {
            *dropped_samples = total;
        }
        return segments;
    }

    const int64_t frame_count = total / frame;
    std::vector<float> rms(static_cast<size_t>(frame_count), 0.0F);
    if (frame_count > 0) {
        const auto frames =
            samples.to(torch::kFloat32)
                .narrow(0, 0, frame_count * frame)
                .reshape({frame_count, frame});
        const auto energy = frames.pow(2).mean({1}).sqrt().to(torch::kCPU).contiguous();
        std::memcpy(rms.data(), energy.data_ptr<float>(),
                    sizeof(float) * static_cast<size_t>(frame_count));
    }

    int64_t start = 0;
    while (start < total) {
        const int64_t remaining = total - start;
        if (remaining < min_len) {
            if (dropped_samples != nullptr) {
                *dropped_samples = remaining;
            }
            break;
        }
        if (remaining <= max_len) {
            segments.push_back({start, remaining});
            break;
        }
        const int64_t window_begin = start + min_len;
        const int64_t window_end = std::min(start + max_len, total);
        const int64_t first_frame = (window_begin + frame - 1) / frame;
        const int64_t last_frame = window_end / frame;  // 开区间
        int64_t cut = window_end;
        if (frame_count > 0 && first_frame < last_frame) {
            int64_t best_frame = first_frame;
            for (int64_t index = first_frame + 1; index < last_frame; ++index) {
                if (rms[static_cast<size_t>(index)] < rms[static_cast<size_t>(best_frame)]) {
                    best_frame = index;
                }
            }
            cut = (best_frame + 1) * frame;
        }
        cut = std::clamp(cut, window_begin, window_end);
        segments.push_back({start, cut - start});
        start = cut;
    }
    return segments;
}

// ============================================================================
// 官方 RVC 预处理对齐（official_slicer=true）
//
// 严格照 RVC 仓库：
//   - train/preprocess.py：整段 48Hz 高通（不归一化）→ 对 Slicer2 的每个 slice 做 chunk 循环
//         per=3.7s, overlap=0.3s, tail=per+overlap=4.0s
//         start = int(sr*(per-overlap)*i)
//         while len(audio[start:]) > tail*sr: tmp = audio[start:start+int(per*sr)]; norm_write(tmp); i++
//         否则 tmp = audio[start:]; norm_write(tmp); break
//   - train/dataset/slicer2.py：Slicer(sr, threshold=-42, min_length=1500, min_interval=400,
//         hop_size=15, max_sil_kept=500) 与内联版 librosa.get_rms
//     （constant 补 frame_length//2、帧内 mean(|x|^2)、hop 抽样、sqrt）
//   - norm_write：peak=max(|x|)；非 finite / <=0 / >2.5 丢弃；否则
//         y = x/peak*(0.9*0.75) + (1-0.75)*x
// 抛出的错误信息带参数，便于排查；取整用 std::nearbyint（等价 Python round 的 banker's rounding）。
// ============================================================================

constexpr double kOfficialSlicerThresholdDb = -42.0;
constexpr int64_t kOfficialSlicerMinLengthMs = 1500;
constexpr int64_t kOfficialSlicerMinIntervalMs = 400;
constexpr int64_t kOfficialSlicerHopSizeMs = 15;
constexpr int64_t kOfficialSlicerMaxSilKeptMs = 500;

struct SlicerParams {
    double threshold = 0.0;    // 10^(threshold_db/20)
    int64_t hop_size = 0;      // samples
    int64_t win_size = 0;      // rms 帧长（samples）
    int64_t min_length = 0;    // frames
    int64_t min_interval = 0;  // frames
    int64_t max_sil_kept = 0;  // frames
};

/// slicer2.py::Slicer.__init__ 的参数推导（参数固定为 RVC preprocess.py 的取值）。
std::expected<SlicerParams, std::string> make_slicer_params(int sample_rate) {
    // 官方校验（ms 单位）：min_length >= min_interval >= hop_size，max_sil_kept >= hop_size。
    static_assert(kOfficialSlicerMinLengthMs >= kOfficialSlicerMinIntervalMs &&
                      kOfficialSlicerMinIntervalMs >= kOfficialSlicerHopSizeMs,
                  "Slicer2 参数需满足 min_length >= min_interval >= hop_size");
    static_assert(kOfficialSlicerMaxSilKeptMs >= kOfficialSlicerHopSizeMs,
                  "Slicer2 参数需满足 max_sil_kept >= hop_size");
    SlicerParams params;
    params.threshold = std::pow(10.0, kOfficialSlicerThresholdDb / 20.0);
    params.hop_size = static_cast<int64_t>(std::nearbyint(
        static_cast<double>(sample_rate) * static_cast<double>(kOfficialSlicerHopSizeMs) / 1000.0));
    const double min_interval_samples = static_cast<double>(sample_rate) *
                                        static_cast<double>(kOfficialSlicerMinIntervalMs) / 1000.0;
    params.win_size = std::min<int64_t>(static_cast<int64_t>(std::nearbyint(min_interval_samples)),
                                        4 * params.hop_size);
    params.min_length = static_cast<int64_t>(std::nearbyint(
        static_cast<double>(sample_rate) * static_cast<double>(kOfficialSlicerMinLengthMs) / 1000.0 /
        static_cast<double>(params.hop_size)));
    params.min_interval = static_cast<int64_t>(
        std::nearbyint(min_interval_samples / static_cast<double>(params.hop_size)));
    params.max_sil_kept = static_cast<int64_t>(std::nearbyint(
        static_cast<double>(sample_rate) * static_cast<double>(kOfficialSlicerMaxSilKeptMs) / 1000.0 /
        static_cast<double>(params.hop_size)));
    if (params.hop_size <= 0 || params.win_size <= 0 || params.min_length <= 0 ||
        params.min_interval <= 0 || params.max_sil_kept <= 0) {
        return std::unexpected(std::format(
            "official_slicer: sample_rate={} 推导出的 Slicer2 参数非法（hop={} win={} min_length={} "
            "min_interval={} max_sil_kept={}）",
            sample_rate, params.hop_size, params.win_size, params.min_length, params.min_interval,
            params.max_sil_kept));
    }
    return params;
}

/// slicer2.py 内联的 librosa.get_rms：constant 补 frame_length//2 后帧化，
/// 每帧 mean(|x|^2) 再 sqrt；帧按 hop 抽样。
std::vector<double> librosa_get_rms(const Tensor& samples, int64_t frame_length,
                                    int64_t hop_length) {
    const Tensor values = samples.detach().to(torch::kCPU).to(torch::kFloat64).contiguous();
    const double* data = values.data_ptr<double>();
    const int64_t count = values.numel();
    std::vector<double> rms;
    const int64_t padding = frame_length / 2;
    const int64_t padded = count + 2 * padding;
    if (padded < frame_length || hop_length <= 0 || frame_length <= 0) {
        return rms;
    }
    const int64_t full_frames = padded - frame_length + 1;
    rms.reserve(static_cast<size_t>((full_frames + hop_length - 1) / hop_length));
    for (int64_t start = 0; start < full_frames; start += hop_length) {
        double power = 0.0;
        for (int64_t offset = 0; offset < frame_length; ++offset) {
            const int64_t index = start + offset - padding;
            if (index >= 0 && index < count) {
                const double value = data[index];
                power += value * value;
            }
        }
        rms.push_back(std::sqrt(power / static_cast<double>(frame_length)));
    }
    return rms;
}

/// np.argmin 语义：区间内第一个最小值。
int64_t argmin_range(const std::vector<double>& values, int64_t begin, int64_t end_exclusive) {
    const int64_t end = std::min<int64_t>(end_exclusive, static_cast<int64_t>(values.size()));
    if (end <= begin) {
        return begin;
    }
    int64_t best = begin;
    for (int64_t index = begin + 1; index < end; ++index) {
        if (values[static_cast<size_t>(index)] < values[static_cast<size_t>(best)]) {
            best = index;
        }
    }
    return best;
}

/// slicer2.py::Slicer.slice 的等价实现：返回按 hop 对齐的样本区间 [start, length)。
std::expected<std::vector<Segment>, std::string> slicer2_slices(const Tensor& samples,
                                                                int sample_rate) {
    auto params = make_slicer_params(sample_rate);
    if (!params) {
        return std::unexpected(params.error());
    }
    const int64_t total = samples.numel();
    std::vector<Segment> slices;
    // slicer2.py 原样照抄：if samples.shape[0] <= self.min_length: return [waveform]
    // （这里比较的是采样数与帧数，官方实现如此，保持行为一致）
    if (total <= params->min_length) {
        if (total > 0) {
            slices.push_back({0, total});
        }
        return slices;
    }
    const std::vector<double> rms_list = librosa_get_rms(samples, params->win_size, params->hop_size);
    const int64_t total_frames = static_cast<int64_t>(rms_list.size());
    if (total_frames == 0) {
        slices.push_back({0, total});
        return slices;
    }

    struct SilenceTag {
        int64_t begin = 0;
        int64_t end = 0;
    };
    std::vector<SilenceTag> tags;
    std::optional<int64_t> silence_start;
    int64_t clip_start = 0;
    for (int64_t i = 0; i < total_frames; ++i) {
        const double rms = rms_list[static_cast<size_t>(i)];
        if (rms < params->threshold) {
            if (!silence_start) {
                silence_start = i;
            }
            continue;
        }
        if (!silence_start) {
            continue;
        }
        const bool is_leading_silence = (*silence_start == 0 && i > params->max_sil_kept);
        const bool need_slice_middle = (i - *silence_start >= params->min_interval) &&
                                       (i - clip_start >= params->min_length);
        if (!is_leading_silence && !need_slice_middle) {
            silence_start.reset();
            continue;
        }
        if (i - *silence_start <= params->max_sil_kept) {
            const int64_t pos = argmin_range(rms_list, *silence_start, i + 1);
            if (*silence_start == 0) {
                tags.push_back({0, pos});
            } else {
                tags.push_back({pos, pos});
            }
            clip_start = pos;
        } else if (i - *silence_start <= params->max_sil_kept * 2) {
            // argmin_range 返回绝对帧下标（等价 numpy 切片 argmin + begin），不要再加 begin。
            const int64_t pos = argmin_range(rms_list, i - params->max_sil_kept,
                                             *silence_start + params->max_sil_kept + 1);
            const int64_t pos_l = argmin_range(rms_list, *silence_start,
                                               *silence_start + params->max_sil_kept + 1);
            const int64_t pos_r = argmin_range(rms_list, i - params->max_sil_kept, i + 1);
            if (*silence_start == 0) {
                tags.push_back({0, pos_r});
                clip_start = pos_r;
            } else {
                tags.push_back({std::min(pos_l, pos), std::max(pos_r, pos)});
                clip_start = std::max(pos_r, pos);
            }
        } else {
            const int64_t pos_l = argmin_range(rms_list, *silence_start,
                                               *silence_start + params->max_sil_kept + 1);
            const int64_t pos_r = argmin_range(rms_list, i - params->max_sil_kept, i + 1);
            if (*silence_start == 0) {
                tags.push_back({0, pos_r});
            } else {
                tags.push_back({pos_l, pos_r});
            }
            clip_start = pos_r;
        }
        silence_start.reset();
    }
    // 尾部静音
    if (silence_start && total_frames - *silence_start >= params->min_interval) {
        const int64_t silence_end = std::min(total_frames, *silence_start + params->max_sil_kept);
        const int64_t pos = argmin_range(rms_list, *silence_start, silence_end + 1);
        tags.push_back({pos, total_frames + 1});
    }
    if (tags.empty()) {
        slices.push_back({0, total});
        return slices;
    }
    const auto apply_slice = [&](int64_t begin, int64_t end) {
        const int64_t start = std::min(total, begin * params->hop_size);
        const int64_t stop = std::min(total, end * params->hop_size);
        if (stop > start) {
            slices.push_back({start, stop - start});
        }
    };
    if (tags.front().begin > 0) {
        apply_slice(0, tags.front().begin);
    }
    for (size_t index = 0; index + 1 < tags.size(); ++index) {
        apply_slice(tags[index].end, tags[index + 1].begin);
    }
    if (tags.back().end < total_frames) {
        apply_slice(tags.back().end, total_frames);
    }
    return slices;
}

/// preprocess.py::pipeline 的 chunk 循环（在 slice 内按 per/overlap/tail 切块）。
std::vector<Segment> official_chunks(const Segment& slice, int sample_rate, double per_seconds,
                                     double overlap_seconds, double tail_seconds) {
    std::vector<Segment> chunks;
    const double step_seconds = per_seconds - overlap_seconds;
    const double per_samples = per_seconds * static_cast<double>(sample_rate);
    const double tail_samples = tail_seconds * static_cast<double>(sample_rate);
    int64_t index = 0;
    while (true) {
        const int64_t start = static_cast<int64_t>(static_cast<double>(sample_rate) * step_seconds *
                                                   static_cast<double>(index));
        ++index;
        const int64_t remaining = slice.length - start;  // Python: len(audio[start:])
        if (static_cast<double>(remaining) > tail_samples) {
            const int64_t end = std::min(slice.length, start + static_cast<int64_t>(per_samples));
            if (end > start) {
                chunks.push_back({slice.start + start, end - start});
            }
            continue;
        }
        const int64_t tail_begin = std::clamp<int64_t>(start, 0, slice.length);
        if (slice.length > tail_begin) {
            chunks.push_back({slice.start + tail_begin, slice.length - tail_begin});
        }
        break;
    }
    return chunks;
}

/// official 路径：整段只做高通（不归一化），保持 float64 交给 Slicer2/chunk norm_write。
std::expected<Tensor, std::string> apply_highpass_float64(const Tensor& samples, int sample_rate,
                                                          bool highpass) {
    const Tensor input = samples.detach().to(torch::kCPU).to(torch::kFloat32).contiguous();
    const float* raw = input.data_ptr<float>();
    std::vector<double> work(raw, raw + input.numel());
    if (highpass) {
        const ButterCoefficients* coefficients = find_butter_highpass(sample_rate);
        if (coefficients == nullptr) {
            return std::unexpected(std::format(
                "48Hz 5 阶 Butterworth 高通系数未内置 sample_rate={}（支持 16000/24000/32000/"
                "40000/44100/48000；其它采样率请设 highpass=false，或用 "
                "code/tools/ref/dump_dataset_preprocess_ref.py 生成系数后加入 dataset.cpp）",
                sample_rate));
        }
        highpass_filter_48hz(work, *coefficients);
    }
    return torch::from_blob(work.data(), {static_cast<int64_t>(work.size())},
                            torch::TensorOptions().dtype(torch::kFloat64))
        .clone();
}

/// norm_write：对一个 chunk（float64）做 peak 校验 + 峰值归一化，返回 float32 [N]。
std::expected<Tensor, std::string> normalize_chunk_float32(const Tensor& chunk) {
    const Tensor values = chunk.detach().to(torch::kCPU).to(torch::kFloat64).contiguous();
    const double* data = values.data_ptr<double>();
    std::vector<double> work(data, data + values.numel());
    auto normalized = normalize_peak(work);
    if (!normalized) {
        return std::unexpected(normalized.error());
    }
    return torch::from_blob(work.data(), {static_cast<int64_t>(work.size())},
                            torch::TensorOptions().dtype(torch::kFloat64))
        .to(torch::kFloat32)
        .contiguous();
}

// ============================================================================
// M-T2 特征工具（mel / pitch / 帧对齐）
//
// 使用 rvc/train/features.hpp（task-14 / P0-3）：
//   log_mel_spectrogram: 官方 train/mel_processing.py 训练口径
//                        （center=False + reflect pad (n_fft-hop)/2、eps 2e-7、clamp 2e-6），
//                        参数按采样率取 training_mel_params_for_sample_rate：
//                        32k=1024/320/80、40k=2048/400/125、48k=2048/480/128；
//   pitch_from_f0:       f0 清音帧按 np.interp 线性插值，再转 RVC coarse/fine pitch。
// 采样率必须是 100Hz 帧率的整数倍（build_dataset 已校验），且训练循环
// （src/train/trainer.cpp 的 y_hat_mel）必须用同一套 training_mel_params 计算。
// ============================================================================

/// audio [N] float32（目标采样率）→ 对数 mel [n_mels, T100]（官方公式）。
Tensor compute_log_mel(const Tensor& audio, const rvc::train::MelParams& params) {
    return rvc::train::log_mel_spectrogram(audio, params, /*center=*/false).contiguous();
}

// ============================================================================
// 特征文件（二进制）
// ============================================================================

template <typename T>
void write_scalar(std::ofstream& stream, T value) {
    stream.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

template <typename T>
bool read_scalar(std::ifstream& stream, T& value) {
    stream.read(reinterpret_cast<char*>(&value), sizeof(T));
    return static_cast<bool>(stream);
}

/// 写一段特征：magic + 版本 + 张量表（见 dataset.hpp 的格式说明）。
std::expected<void, std::string> save_feature_file(
    const std::filesystem::path& path,
    const std::vector<std::pair<std::string, Tensor>>& tensors) {
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    if (!stream) {
        return std::unexpected("无法写入特征文件：" + to_utf8(path));
    }
    stream.write(kFeatureMagic.data(), static_cast<std::streamsize>(kFeatureMagic.size()));
    write_scalar(stream, kFeatureFormatVersion);
    write_scalar(stream, static_cast<uint32_t>(tensors.size()));
    for (const auto& [name, tensor] : tensors) {
        auto cpu = tensor.detach().to(torch::kCPU).contiguous();
        uint8_t dtype = kTensorDtypeFloat32;
        if (cpu.scalar_type() == torch::kInt64) {
            dtype = kTensorDtypeInt64;
        } else if (cpu.scalar_type() != torch::kFloat32) {
            cpu = cpu.to(torch::kFloat32);
        }
        const auto shape = cpu.sizes().vec();
        const auto name_size = static_cast<uint16_t>(name.size());
        write_scalar(stream, name_size);
        stream.write(name.data(), static_cast<std::streamsize>(name.size()));
        write_scalar(stream, static_cast<uint8_t>(shape.size()));
        write_scalar(stream, dtype);
        for (const auto dim : shape) {
            write_scalar(stream, static_cast<int64_t>(dim));
        }
        const size_t element_size = dtype == kTensorDtypeInt64 ? sizeof(int64_t) : sizeof(float);
        const size_t bytes = static_cast<size_t>(cpu.numel()) * element_size;
        stream.write(static_cast<const char*>(cpu.data_ptr()), static_cast<std::streamsize>(bytes));
    }
    stream.close();
    if (!stream) {
        return std::unexpected("写入特征文件失败：" + to_utf8(path));
    }
    return {};
}

/// 读一段特征文件 → 名字到张量（CPU）。
std::expected<std::unordered_map<std::string, Tensor>, std::string> load_feature_file(
    const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        return std::unexpected("无法打开特征文件：" + to_utf8(path));
    }
    std::array<char, kFeatureMagic.size()> magic{};
    stream.read(magic.data(), static_cast<std::streamsize>(magic.size()));
    if (!stream || magic != kFeatureMagic) {
        return std::unexpected("特征文件 magic 不匹配：" + to_utf8(path));
    }
    uint32_t version = 0;
    uint32_t count = 0;
    if (!read_scalar(stream, version) || version != kFeatureFormatVersion) {
        return std::unexpected("不支持的特征文件版本：" + to_utf8(path));
    }
    if (!read_scalar(stream, count)) {
        return std::unexpected("特征文件头损坏：" + to_utf8(path));
    }
    std::unordered_map<std::string, Tensor> tensors;
    for (uint32_t index = 0; index < count; ++index) {
        uint16_t name_length = 0;
        if (!read_scalar(stream, name_length) || name_length > kMaxTensorNameLength) {
            return std::unexpected("特征文件张量名损坏：" + to_utf8(path));
        }
        std::string name(name_length, '\0');
        stream.read(name.data(), static_cast<std::streamsize>(name_length));
        uint8_t rank = 0;
        uint8_t dtype = 0;
        if (!read_scalar(stream, rank) || !read_scalar(stream, dtype) || rank > kMaxTensorRank) {
            return std::unexpected("特征文件张量头损坏：" + to_utf8(path));
        }
        std::vector<int64_t> shape(static_cast<size_t>(rank), 0);
        int64_t numel = 1;
        for (int64_t dim = 0; dim < static_cast<int64_t>(rank); ++dim) {
            if (!read_scalar(stream, shape[static_cast<size_t>(dim)]) || shape[static_cast<size_t>(dim)] < 0) {
                return std::unexpected("特征文件形状损坏：" + to_utf8(path));
            }
            numel *= shape[static_cast<size_t>(dim)];
        }
        const size_t element_size = dtype == kTensorDtypeInt64 ? sizeof(int64_t) : sizeof(float);
        if (numel < 0 || numel > (1LL << 28)) {
            return std::unexpected("特征文件张量过大：" + to_utf8(path));
        }
        const auto options = torch::TensorOptions()
                                 .dtype(dtype == kTensorDtypeInt64 ? torch::kInt64 : torch::kFloat32)
                                 .device(torch::kCPU);
        Tensor tensor = torch::empty(shape, options);
        stream.read(reinterpret_cast<char*>(tensor.data_ptr()),
                    static_cast<std::streamsize>(static_cast<size_t>(numel) * element_size));
        if (!stream) {
            return std::unexpected("特征文件数据截断：" + to_utf8(path));
        }
        if (!tensors.emplace(name, std::move(tensor)).second) {
            return std::unexpected("特征文件张量名重复：" + name);
        }
    }
    return tensors;
}

// ============================================================================
// manifest.json
// ============================================================================

struct ManifestEntry {
    std::string feats;
    std::string src;
    double duration = 0.0;
    int64_t hubert_frames = 0;
    int64_t spec_frames = 0;
    /// 多说话人数据集：该段所属 speaker id（单说话人恒 0；旧 manifest 无该字段时按 0 读取）。
    int64_t speaker_id = 0;
    /// 该段预处理后音频的 RMS（sqrt(mean(x^2))，float64 计算）；旧 manifest 缺字段时为 0。
    double rms = 0.0;
    /// 该段预处理后 48k 波形长度 [N]；旧 manifest 无此字段时为空（不读 waveform）。
    std::vector<int64_t> audio_shape;
    /// 预处理清单和含训练重复的最终清单记录分块位置，供官方布局和索引分组使用。
    ///   chunk_index = 该输入音频内第几个 chunk（官方命名 <input_index>_<chunk_index> 的后半段）；
    ///   repeat_index / repeat = 多说话人 repeat 展开的序号与总次数（官方 filelist 用 repeat 重复行）；
    ///   output_key = 多说话人清单里的官方 output_key（官方命名 ms%04d_s%03d_<sha1>_<chunk>）；
    /// 旧预处理清单没有这些字段时按 chunk_index=0/repeat_index=0/repeat=1/output_key 空读取。
    int64_t chunk_index = 0;
    int64_t repeat_index = 0;
    int64_t repeat = 1;
    std::string output_key;
};

/// P0-3：数据集 mel 口径（spec 的语义）。旧 manifest 没有该节 → std::nullopt，
/// load_sample 会拒绝（需要重建数据集）。
struct MelManifest {
    int64_t n_fft = 0;
    int64_t hop_length = 0;
    int64_t win_length = 0;
    int64_t n_mels = 0;
    double fmin = 0.0;
    double fmax = 0.0;
    bool center = true;
};

struct Manifest {
    bool has_training_mute = false;
    int sample_rate = 0;
    bool if_f0 = true;
    std::string f0_method = "rmvpe";
    std::string feature_version;
    int64_t hubert_dim = 0;
    /// P0-3 起记录；nullopt = P0-3 之前构建的旧数据集（mel 口径可能是 center=True/1e-5/128）。
    std::optional<MelManifest> mel;
    bool highpass = true;
    bool normalize = true;
    bool official_slicer = false;
    double official_per_seconds = 3.7;
    double official_overlap_seconds = 0.3;
    double official_tail_seconds = 4.0;
    /// 多说话人数据集：true 时写 speakers 与每条样本的 speaker_id。
    bool multispeaker = false;
    std::vector<SpeakerInfo> speakers;
    std::vector<ManifestEntry> samples;
};

std::expected<void, std::string> write_manifest(const std::filesystem::path& path,
                                                const Manifest& manifest, bool preprocessed = false) {
    try {
        json::object root;
        root["format"] = json::value(preprocessed ? "rvc_preprocessed_dataset" : "rvc_train_dataset");
        root["version"] = json::value(1);
        if (manifest.has_training_mute) root["training_mute"] = true;
        root["sample_rate"] = json::value(static_cast<int64_t>(manifest.sample_rate));
        root["if_f0"] = json::value(manifest.if_f0);
        if (manifest.if_f0) root["f0_method"] = json::value(manifest.f0_method);
        root["feature_version"] = json::value(manifest.feature_version);
        root["hubert_dim"] = json::value(manifest.hubert_dim);
        if (manifest.mel) {
            json::object mel;
            mel["n_fft"] = json::value(manifest.mel->n_fft);
            mel["hop_length"] = json::value(manifest.mel->hop_length);
            mel["win_length"] = json::value(manifest.mel->win_length);
            mel["n_mels"] = json::value(manifest.mel->n_mels);
            mel["fmin"] = json::value(manifest.mel->fmin);
            mel["fmax"] = json::value(manifest.mel->fmax);
            mel["center"] = json::value(manifest.mel->center);
            root["mel"] = json::value(std::move(mel));
        }
        root["highpass"] = json::value(manifest.highpass);
        root["normalize"] = json::value(manifest.normalize);
        root["official_slicer"] = json::value(manifest.official_slicer);
        root["official_per_seconds"] = json::value(manifest.official_per_seconds);
        root["official_overlap_seconds"] = json::value(manifest.official_overlap_seconds);
        root["official_tail_seconds"] = json::value(manifest.official_tail_seconds);
        if (manifest.multispeaker) {
            root["multispeaker"] = json::value(true);
            json::array speakers;
            for (const auto& speaker : manifest.speakers) {
                json::object item;
                item["id"] = json::value(speaker.id);
                item["name"] = json::value(speaker.name);
                speakers.push_back(json::value(std::move(item)));
            }
            root["speakers"] = json::value(std::move(speakers));
        }
        json::array samples;
        for (const auto& entry : manifest.samples) {
            json::object item;
            item["feats"] = json::value(entry.feats);
            item["src"] = json::value(entry.src);
            item["duration"] = json::value(entry.duration);
            item["rms"] = json::value(entry.rms);
            item["hubert_frames"] = json::value(entry.hubert_frames);
            item["spec_frames"] = json::value(entry.spec_frames);
            if (manifest.multispeaker || entry.speaker_id != 0) {
                item["speaker_id"] = json::value(entry.speaker_id);
            }
            json::array audio_shape;
            for (const auto dimension : entry.audio_shape) {
                audio_shape.push_back(json::value(dimension));
            }
            item["audio_shape"] = json::value(std::move(audio_shape));
            if (preprocessed || entry.repeat > 1) {
                // 训练按 repeat 展开；建索引只读第一次出现的特征。
                item["chunk_index"] = json::value(entry.chunk_index);
                item["repeat_index"] = json::value(entry.repeat_index);
                item["repeat"] = json::value(entry.repeat);
                if (!entry.output_key.empty()) {
                    item["output_key"] = json::value(entry.output_key);
                }
            }
            samples.push_back(json::value(std::move(item)));
        }
        root["samples"] = json::value(std::move(samples));
        std::ofstream stream(path, std::ios::binary | std::ios::trunc);
        if (!stream) {
            return std::unexpected("无法写入 manifest：" + to_utf8(path));
        }
        const std::string text = json::serialize(root);
        stream.write(text.data(), static_cast<std::streamsize>(text.size()));
        if (!stream) {
            return std::unexpected("写入 manifest 失败：" + to_utf8(path));
        }
        return {};
    } catch (const std::exception& error) {
        return std::unexpected(std::string{"写入 manifest 失败："} + error.what());
    }
}

const json::value& require_field(const json::object& object, std::string_view key) {
    const json::value* found = object.if_contains(key);
    if (found == nullptr) {
        throw std::runtime_error("manifest 缺少字段：" + std::string{key});
    }
    return *found;
}

int64_t json_int(const json::object& object, std::string_view key) {
    const json::value& value = require_field(object, key);
    if (!value.is_int64() && !value.is_uint64()) {
        throw std::runtime_error("manifest 字段不是整数：" + std::string{key});
    }
    return value.to_number<int64_t>();
}

double json_double(const json::object& object, std::string_view key) {
    const json::value& value = require_field(object, key);
    if (value.is_double()) {
        return value.to_number<double>();
    }
    return static_cast<double>(json_int(object, key));
}

bool json_bool(const json::object& object, std::string_view key) {
    const json::value& value = require_field(object, key);
    if (!value.is_bool()) {
        throw std::runtime_error("manifest 字段不是 bool：" + std::string{key});
    }
    return value.as_bool();
}

std::string json_string(const json::object& object, std::string_view key) {
    const json::value& value = require_field(object, key);
    if (!value.is_string()) {
        throw std::runtime_error("manifest 字段不是字符串：" + std::string{key});
    }
    return std::string{value.as_string().c_str()};
}

std::expected<Manifest, std::string> read_manifest(const std::filesystem::path& path, bool preprocessed = false) {
    try {
        std::ifstream stream(path, std::ios::binary);
        if (!stream) {
            return std::unexpected("无法打开 manifest：" + to_utf8(path));
        }
        const std::string text((std::istreambuf_iterator<char>(stream)),
                               std::istreambuf_iterator<char>());
        const json::value root_value = json::parse(text);
        if (!root_value.is_object()) {
            return std::unexpected("manifest 根节点不是对象：" + to_utf8(path));
        }
        const json::object& root = root_value.as_object();
        if (json_string(root, "format") != (preprocessed ? "rvc_preprocessed_dataset" : "rvc_train_dataset")) {
            return std::unexpected("不是 rvc_train_dataset 的 manifest：" + to_utf8(path));
        }
        if (json_int(root, "version") != 1) {
            return std::unexpected("不支持的 manifest 版本：" + to_utf8(path));
        }
        Manifest manifest;
        manifest.sample_rate = static_cast<int>(json_int(root, "sample_rate"));
        if (const auto* mute = root.if_contains("training_mute"))
            manifest.has_training_mute = mute->as_bool();
        manifest.if_f0 = json_bool(root, "if_f0");
        if (root.if_contains("f0_method")) manifest.f0_method = json_string(root, "f0_method");
        manifest.feature_version = json_string(root, "feature_version");
        manifest.hubert_dim = json_int(root, "hubert_dim");
        if (const json::value* value = root.if_contains("mel"); value != nullptr) {
            if (!value->is_object()) {
                return std::unexpected("manifest 字段不是对象：mel");
            }
            const json::object& mel = value->as_object();
            MelManifest parsed;
            parsed.n_fft = json_int(mel, "n_fft");
            parsed.hop_length = json_int(mel, "hop_length");
            parsed.win_length = json_int(mel, "win_length");
            parsed.n_mels = json_int(mel, "n_mels");
            parsed.fmin = json_double(mel, "fmin");
            parsed.fmax = json_double(mel, "fmax");
            parsed.center = json_bool(mel, "center");
            manifest.mel = parsed;
        }
        if (const json::value* value = root.if_contains("highpass"); value != nullptr) {
            manifest.highpass = value->is_bool() ? value->as_bool() : true;
        }
        if (const json::value* value = root.if_contains("normalize"); value != nullptr) {
            manifest.normalize = value->is_bool() ? value->as_bool() : true;
        }
        if (const json::value* value = root.if_contains("official_slicer"); value != nullptr) {
            manifest.official_slicer = value->is_bool() ? value->as_bool() : false;
        }
        const auto read_optional_double = [&root](std::string_view key, double fallback) {
            const json::value* value = root.if_contains(key);
            if (value == nullptr) {
                return fallback;
            }
            if (value->is_double()) {
                return value->to_number<double>();
            }
            if (value->is_int64() || value->is_uint64()) {
                return static_cast<double>(value->to_number<int64_t>());
            }
            return fallback;
        };
        manifest.official_per_seconds = read_optional_double("official_per_seconds", 3.7);
        manifest.official_overlap_seconds = read_optional_double("official_overlap_seconds", 0.3);
        manifest.official_tail_seconds = read_optional_double("official_tail_seconds", 4.0);
        if (const json::value* value = root.if_contains("multispeaker"); value != nullptr) {
            manifest.multispeaker = value->is_bool() && value->as_bool();
        }
        if (const json::value* value = root.if_contains("speakers"); value != nullptr && value->is_array()) {
            for (const auto& item : value->as_array()) {
                if (!item.is_object()) {
                    throw std::runtime_error("manifest speakers 元素不是对象");
                }
                const json::object& object = item.as_object();
                SpeakerInfo speaker;
                speaker.id = json_int(object, "id");
                speaker.name = json_string(object, "name");
                manifest.speakers.push_back(std::move(speaker));
            }
            std::sort(manifest.speakers.begin(), manifest.speakers.end(),
                      [](const SpeakerInfo& a, const SpeakerInfo& b) { return a.id < b.id; });
        }
        const auto& samples = require_field(root, "samples").as_array();
        manifest.samples.reserve(samples.size());
        for (const auto& item : samples) {
            if (!item.is_object()) {
                return std::unexpected("manifest samples 元素不是对象");
            }
            const json::object& object = item.as_object();
            ManifestEntry entry;
            entry.feats = json_string(object, "feats");
            entry.src = json_string(object, "src");
            entry.duration = json_double(object, "duration");
            entry.hubert_frames = json_int(object, "hubert_frames");
            entry.spec_frames = json_int(object, "spec_frames");
            if (const json::value* value = object.if_contains("speaker_id"); value != nullptr) {
                if (!value->is_int64() && !value->is_uint64()) {
                    throw std::runtime_error("manifest 字段不是整数：speaker_id");
                }
                entry.speaker_id = value->to_number<int64_t>();
            }
            // 旧 manifest 没有 rms 字段（M-T6 之前生成），按 0 兼容读取。
            if (const json::value* value = object.if_contains("rms"); value != nullptr) {
                entry.rms = value->is_double() ? value->to_number<double>()
                                               : static_cast<double>(json_double(object, "rms"));
            }
            // T-6b：旧 manifest 没有 audio_shape，视为“没有存波形”。
            if (const json::value* value = object.if_contains("audio_shape"); value != nullptr) {
                if (!value->is_array()) {
                    throw std::runtime_error("manifest 字段不是数组：audio_shape");
                }
                for (const auto& dimension : value->as_array()) {
                    entry.audio_shape.push_back(dimension.to_number<int64_t>());
                }
            }
            // 旧清单缺少定位信息时保持原有的读法。
            const auto read_optional_int = [&object](std::string_view key, int64_t fallback) {
                const json::value* value = object.if_contains(key);
                if (value == nullptr) return fallback;
                if (value->is_int64() || value->is_uint64()) return value->to_number<int64_t>();
                return fallback;
            };
            entry.chunk_index = read_optional_int("chunk_index", 0);
            entry.repeat_index = read_optional_int("repeat_index", 0);
            entry.repeat = read_optional_int("repeat", 1);
            if (const json::value* value = object.if_contains("output_key");
                value != nullptr && value->is_string()) {
                entry.output_key = std::string{value->as_string().c_str()};
            }
            manifest.samples.push_back(std::move(entry));
        }
        return manifest;
    } catch (const std::exception& error) {
        return std::unexpected("读取 manifest 失败（" + to_utf8(path) + "）：" + error.what());
    }
}

bool tensor_is_finite(const Tensor& tensor) {
    if (!tensor.is_floating_point()) {
        return true;
    }
    return torch::isfinite(tensor.detach().to(torch::kCPU)).all().item<bool>();
}

std::string format_shape(const Tensor& tensor) {
    std::string text = "(";
    const auto sizes = tensor.sizes();
    for (size_t index = 0; index < sizes.size(); ++index) {
        if (index != 0) {
            text += ", ";
        }
        text += std::to_string(sizes[index]);
    }
    text += ")";
    return text;
}

// ============================================================================
// 并行（官方 WebUI 的 np7 进程数 / preprocess.py 多进程 / extract_f0.py CPU 多进程的
// std::thread 等价物）
//
// 官方依据：
//   - webui.py:2207-2214 np7 slider 默认 int(ceil(n_cpu / 1.5))，传给 preprocess.py n_p；
//   - train/preprocess.py:137-194 pipeline_mp_inp_dir / pipeline_mp_manifest 按文件切到 n_p 个
//     multiprocessing.Process（noparallel 时退化为串行）；
//   - train/dataset/extract_f0.py:198-216 CPU 模式按 n_p 起进程，每个进程处理 paths[i::worker_count]；
//   - train/dataset/extract_hubert_feature.py:79-90 按 n_part（GPU 数）切分，单卡 n_part=1。
// 本实现用共享任务队列的线程池（任务间无共享写：预处理按输入音频、F0/HuBERT 按样本），
// 串行与并行的产物逐位一致（rvc_test_train_dataset 有对比用例）。
// ============================================================================

/// 官方 np7 默认值：int(ceil(n_cpu / 1.5))（webui.py:2212）；请求值 <=0 表示自动，1 = 串行。
int resolve_process_count(int requested) {
    unsigned int cores = std::thread::hardware_concurrency();
    if (cores == 0) {
        cores = 1;
    }
    const int maximum = static_cast<int>(cores);
    const int automatic = std::clamp(
        static_cast<int>(std::ceil(static_cast<double>(cores) / 1.5)), 1, maximum);
    if (requested <= 0) {
        return automatic;
    }
    return std::clamp(requested, 1, maximum);
}

/// 并行 for（任务 i ∈ [0,count)）；fn 必须不共享可变状态。
/// threads<=1 时完全串行执行（不创建线程，保证旧路径逐位一致）。
template <typename Fn>
void parallel_for(size_t count, int threads, Fn&& fn) {
    if (count == 0) {
        return;
    }
    if (threads <= 1 || count == 1) {
        for (size_t index = 0; index < count; ++index) {
            fn(index);
        }
        return;
    }
    const size_t worker_count = std::min<size_t>(static_cast<size_t>(threads), count);
    std::atomic<size_t> next{0};
    std::vector<std::thread> workers;
    workers.reserve(worker_count);
    for (size_t worker = 0; worker < worker_count; ++worker) {
        workers.emplace_back([&]() {
            while (true) {
                const size_t index = next.fetch_add(1, std::memory_order_relaxed);
                if (index >= count) {
                    return;
                }
                fn(index);
            }
        });
    }
    for (auto& worker : workers) {
        worker.join();
    }
}

/// 数据集输入目录的音频扩展名（与多说话人扫描/CLI 批量转换一致）。
constexpr std::array<std::string_view, 11> kDatasetAudioExtensions{
    ".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus", ".aac", ".wma", ".mp4", ".mkv", ".mov"};

/// 目录 → 音频文件列表（官方 webui.py:2262-2266「输入训练文件夹」；preprocess.py:139-147
/// os.listdir 只看直接文件，递归是 C++ 便利超集，由 input_dir_recursive 显式选择）。
std::expected<std::vector<std::string>, std::string> collect_input_directory(
    const std::string& directory_text, bool recursive) {
    const auto directory = rvc::core::utf8_path(directory_text);
    std::error_code error;
    if (!std::filesystem::is_directory(directory, error)) {
        return std::unexpected("输入素材目录不存在：" + directory_text);
    }
    std::vector<std::string> files;
    const auto is_audio = [](const std::filesystem::path& path) {
        std::string extension = to_utf8(path.extension());
        for (char& value : extension) {
            value = static_cast<char>(std::tolower(static_cast<unsigned char>(value)));
        }
        return std::ranges::find(kDatasetAudioExtensions, std::string_view{extension}) !=
               kDatasetAudioExtensions.end();
    };
    if (recursive) {
        for (std::filesystem::recursive_directory_iterator iterator(
                 directory, std::filesystem::directory_options::skip_permission_denied, error);
             iterator != std::filesystem::recursive_directory_iterator(); iterator.increment(error)) {
            if (error) {
                return std::unexpected("遍历输入素材目录失败：" + error.message());
            }
            std::error_code entry_error;
            if (iterator->is_regular_file(entry_error) && !entry_error && is_audio(iterator->path())) {
                files.push_back(to_utf8(iterator->path()));
            }
        }
    } else {
        for (std::filesystem::directory_iterator iterator(
                 directory, std::filesystem::directory_options::skip_permission_denied, error);
             iterator != std::filesystem::directory_iterator(); iterator.increment(error)) {
            if (error) {
                return std::unexpected("遍历输入素材目录失败：" + error.message());
            }
            std::error_code entry_error;
            if (iterator->is_regular_file(entry_error) && !entry_error && is_audio(iterator->path())) {
                files.push_back(to_utf8(iterator->path()));
            }
        }
    }
    std::sort(files.begin(), files.end());
    return files;
}

}  // namespace

// ============================================================================
// 公共 API
// ============================================================================

namespace {

template <class T>
T dataset_value(std::expected<T, std::string> result) {
    if (!result) throw std::runtime_error(result.error());
    return std::move(*result);
}

} // namespace

class DatasetDirectoryLock {
public:
    DatasetDirectoryLock(const std::filesystem::path& root, bool write) {
        if (root.empty()) throw std::runtime_error("dataset_dir 为空");
        if (write) std::filesystem::create_directories(root);
        const auto file = root / ".rvc-stage.lock";
#ifdef _WIN32
        handle_ = CreateFileW(file.c_str(), write ? GENERIC_READ | GENERIC_WRITE : GENERIC_READ,
                              FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, write ? OPEN_ALWAYS : OPEN_EXISTING,
                              FILE_ATTRIBUTE_NORMAL, nullptr);
        if (handle_ == INVALID_HANDLE_VALUE) throw std::runtime_error("无法打开数据集锁：" + to_utf8(file));
        OVERLAPPED operation{};
        const auto flags = LOCKFILE_FAIL_IMMEDIATELY | (write ? LOCKFILE_EXCLUSIVE_LOCK : 0);
        if (LockFileEx(handle_, flags, 0, 1, 0, &operation)) return;
        CloseHandle(handle_);
#else
        handle_ = open(file.c_str(), (write ? O_RDWR | O_CREAT : O_RDONLY) | O_CLOEXEC, 0666);
        if (handle_ == -1) throw std::runtime_error("无法打开数据集锁：" + to_utf8(file));
        if (flock(handle_, (write ? LOCK_EX : LOCK_SH) | LOCK_NB) == 0) return;
        close(handle_);
#endif
        throw std::runtime_error("数据集目录正在处理：" + to_utf8(root));
    }

    ~DatasetDirectoryLock() {
#ifdef _WIN32
        CloseHandle(handle_);
#else
        close(handle_);
#endif
    }
    DatasetDirectoryLock(const DatasetDirectoryLock&) = delete;
    DatasetDirectoryLock& operator=(const DatasetDirectoryLock&) = delete;

private:
#ifdef _WIN32
    HANDLE handle_ = INVALID_HANDLE_VALUE;
#else
    int handle_ = -1;
#endif
};

namespace {

void check_dataset_stop(std::stop_token stop) {
    if (stop.stop_requested()) throw std::runtime_error("数据集处理已取消");
}

constexpr auto kStageRecord = ".rvc-stage.json";

json::object read_stage_record(const std::filesystem::path& directory) {
    const auto file = directory / kStageRecord;
    if (!std::filesystem::exists(file)) return {};
    std::ifstream input(file, std::ios::binary);
    return json::parse(std::string(std::istreambuf_iterator<char>(input), {})).as_object();
}

std::string stage_revision(const json::object& record) {
    return record.empty() ? std::string{} : json_string(record, "revision");
}

void require_stage_revision(const json::object& downstream, std::string_view parent,
                            const std::string& current, std::string_view message) {
    const auto consumed = downstream.empty() ? std::string{} : json_string(downstream, parent);
    if (consumed != current) throw std::runtime_error(std::string(message));
}

bool is_local_stage_directory(const std::filesystem::path& path) {
    return std::filesystem::is_directory(std::filesystem::symlink_status(path)) &&
           std::filesystem::canonical(path) == std::filesystem::canonical(path.parent_path()) / path.filename();
}

bool is_generated_stage(const std::filesystem::path& directory, std::string_view stage) {
    if (!is_local_stage_directory(directory)) return false;
    const auto record = read_stage_record(directory);
    if (!record.empty()) return json_string(record, "stage") == stage;
    if (stage == "preprocessed" || stage == "dataset") {
        return read_manifest(directory / "manifest.json", stage == "preprocessed").has_value();
    }
    for (const auto& file : std::filesystem::directory_iterator(directory)) {
        if (!file.is_regular_file() || !to_utf8(file.path().filename()).starts_with("segment_") ||
            file.path().extension() != ".bin") continue;
        std::ifstream stream(file.path(), std::ios::binary);
        std::array<char, kFeatureMagic.size()> magic{};
        if (stream.read(magic.data(), magic.size()) && magic == kFeatureMagic) return true;
    }
    return false;
}

class DatasetStageDirectory {
public:
    DatasetStageDirectory(std::filesystem::path destination, bool overwrite)
        : destination_(std::move(destination)), transaction_(destination_), stage_(to_utf8(destination_.filename())) {
        transaction_ += ".working";
        work_ = transaction_ / "output";
        previous_ = transaction_ / "previous";
        const auto owner = transaction_ / ".rvc-stage-work";
        if (std::filesystem::exists(std::filesystem::symlink_status(transaction_))) {
            if (!is_local_stage_directory(transaction_) ||
                !std::filesystem::is_regular_file(std::filesystem::symlink_status(owner))) {
                throw std::runtime_error("发现未识别的阶段工作目录：" + to_utf8(transaction_));
            }
            std::ifstream marker(owner, std::ios::binary);
            std::string kind;
            if (!std::getline(marker, kind) || kind != stage_) {
                throw std::runtime_error("阶段工作目录标记不匹配：" + to_utf8(transaction_));
            }
            marker.close();
            if (std::filesystem::exists(previous_) && !std::filesystem::exists(destination_)) {
                std::filesystem::rename(previous_, destination_);
            }
            std::filesystem::remove_all(transaction_);
        }
        if (std::filesystem::exists(std::filesystem::symlink_status(destination_)) &&
            (!overwrite || !is_generated_stage(destination_, stage_))) {
            throw std::runtime_error("数据集阶段目录已存在，请检查输出目录或启用覆盖：" + to_utf8(destination_));
        }
        if (!std::filesystem::create_directory(transaction_)) {
            throw std::runtime_error("无法创建阶段工作目录：" + to_utf8(transaction_));
        }
        try {
            std::ofstream marker;
            marker.exceptions(std::ios::failbit | std::ios::badbit);
            marker.open(owner, std::ios::binary);
            marker << stage_;
            marker.close();
            std::filesystem::create_directory(work_);
        } catch (...) {
            std::error_code ignored;
            std::filesystem::remove_all(transaction_, ignored);
            throw;
        }
    }

    ~DatasetStageDirectory() {
        std::error_code error;
        if (!preserve_for_recovery_) std::filesystem::remove_all(transaction_, error);
    }

    DatasetStageDirectory(const DatasetStageDirectory&) = delete;
    DatasetStageDirectory& operator=(const DatasetStageDirectory&) = delete;

    const std::filesystem::path& work() const { return work_; }
    const std::filesystem::path& destination() const { return destination_; }

    void publish(json::object record = {}) {
        std::random_device random;
        record["stage"] = stage_;
        record["revision"] = std::format("{}-{}-{}", std::chrono::system_clock::now().time_since_epoch().count(),
                                         random(), random());
        std::ofstream file;
        file.exceptions(std::ios::failbit | std::ios::badbit);
        file.open(work_ / kStageRecord, std::ios::binary);
        file << json::serialize(record);
        file.close();

        const bool had_previous = std::filesystem::exists(destination_);
        if (had_previous) std::filesystem::rename(destination_, previous_);
        try {
            std::filesystem::rename(work_, destination_);
        } catch (...) {
            if (had_previous) {
                std::error_code rollback;
                std::filesystem::rename(previous_, destination_, rollback);
                preserve_for_recovery_ = static_cast<bool>(rollback);
            }
            throw;
        }
    }

private:
    std::filesystem::path destination_;
    std::filesystem::path transaction_;
    std::filesystem::path work_;
    std::filesystem::path previous_;
    std::string stage_;
    bool preserve_for_recovery_ = false;
};

bool normalize_dataset_hubert_input(const DatasetOptions& options) {
    const auto model_path = rvc::core::utf8_path(
        options.hubert_config.empty() ? options.hubert_weights : options.hubert_config);
    if (model_path.empty()) return false;
    const auto path = model_path.parent_path() / "preprocessor_config.json";
    if (!std::filesystem::exists(path)) return false;
    std::ifstream input(path, std::ios::binary);
    const auto config = json::parse(std::string(std::istreambuf_iterator<char>(input), {}));
    const auto* field = config.as_object().if_contains("do_normalize");
    return field ? field->as_bool() : true;
}

std::unique_ptr<rvc::models::HubertModel> load_dataset_hubert(const DatasetOptions& options) {
    auto checkpoint = dataset_value(rvc::io::load_checkpoint(rvc::core::utf8_path(options.hubert_weights)));
    auto model = dataset_value(rvc::models::HubertModel::load(
        checkpoint, rvc::core::utf8_path(options.hubert_config)));
    if (!options.device.is_cpu()) model->to(options.device);
    return model;
}

std::unique_ptr<rvc::models::Rmvpe> load_dataset_rmvpe(const DatasetOptions& options) {
    auto checkpoint = dataset_value(rvc::io::load_checkpoint(rvc::core::utf8_path(options.rmvpe_weights)));
    auto model = dataset_value(rvc::models::Rmvpe::load(checkpoint));
    if (!options.device.is_cpu()) model->to(options.device);
    return model;
}

std::shared_ptr<rvc::models::dml::DmlBackend> load_dataset_directml(
        const DatasetOptions& options, bool hubert, bool rmvpe, const DatasetLog& log) {
    if (options.directml_adapter < 0 || (!hubert && !rmvpe)) return {};
    rvc::models::dml::DmlOptions device;
    device.adapter_index = options.directml_adapter;
    device.onnx_dir = rvc::core::utf8_path(options.directml_onnx_dir);
    const auto assets = !options.hubert_weights.empty()
        ? rvc::core::utf8_path(options.hubert_weights) : rvc::core::utf8_path(options.rmvpe_weights);
    device.rvc_root = assets.parent_path().parent_path().parent_path();
    auto backend = dataset_value(rvc::models::dml::DmlBackend::load_features(device, hubert, rmvpe));
    if (backend->info().execution_provider != "dml") {
        throw std::runtime_error("DirectML 特征提取未取得 DirectML 执行提供程序");
    }
    emit_log(log, kLogInfo, "[dataset] DirectML / " + rvc::models::dml::adapter_name(device.adapter_index) +
                           " · ORT " + backend->info().ort_version);
    return backend;
}

Tensor extract_dataset_hubert(rvc::models::HubertModel* hubert, rvc::models::dml::DmlBackend* dml,
                              const Tensor& audio16, bool use_v1, bool normalize) {
    Tensor input = audio16;
    if (normalize) {
        const auto centered = audio16.to(torch::kFloat64) - audio16.mean(torch::kFloat64);
        input = (centered / (centered.square().mean() + 1e-5).sqrt()).to(torch::kFloat32);
    }
    auto features = dml ? dml->hubert_features(input, use_v1) : hubert->extract(input, use_v1);
    return features.detach().to(torch::kCPU, torch::kFloat32).squeeze(0).contiguous();
}

std::vector<float> extract_dataset_f0(rvc::models::Rmvpe* rmvpe, rvc::models::dml::DmlBackend* dml,
                                      const Tensor& audio16) {
    if (rmvpe && dml) return rmvpe->decode(dml->rmvpe_salience(rmvpe->extract_mel(audio16)));
    if (rmvpe) return rmvpe->infer_from_audio(audio16);
    const auto samples = rvc::core::to_vector(audio16);
    if (rvc::models::pm::frame_count(static_cast<int64_t>(samples.size()), 16000) <= 0) return {};
    auto values = rvc::models::pm::pitch_ac(samples);
    // Restore the frames lost to the Praat window before interpolating unvoiced frames.
    const auto frame_count = samples.size() / 160;
    if (values.size() < frame_count) {
        const auto left = (frame_count - values.size() + 1) / 2;
        values.insert(values.begin(), left, 0.0F);
        values.resize(frame_count, 0.0F);
    }
    return values;
}

std::string staged_segment_name(size_t index) {
    return std::format("segment_{:06d}.bin", index);
}

std::filesystem::path staged_segment(const std::filesystem::path& directory, size_t index) {
    return directory / staged_segment_name(index);
}

void require_stage_artifact(const std::filesystem::path& path, std::string_view stage) {
    std::error_code error;
    if (!std::filesystem::is_regular_file(path, error) ||
        std::filesystem::file_size(path, error) == 0 || error) {
        throw std::runtime_error(std::format("{}产物缺失或为空：{}", stage, to_utf8(path)));
    }
}

Manifest read_staged_preprocess(const std::filesystem::path& source) {
    auto input = dataset_value(read_manifest(source / "manifest.json", true));
    if (input.samples.empty()) throw std::runtime_error("预处理清单没有音频片段");
    for (size_t index = 0; index < input.samples.size(); ++index) {
        require_stage_artifact(staged_segment(source / "feats", index), "预处理");
    }
    return input;
}

std::expected<DatasetSummary, std::string> build_dataset_impl(
    const DatasetOptions& options, const DatasetProgress& progress, const DatasetLog& log,
    DatasetStage stage, const Manifest* preprocessed, json::object stage_dependencies = {}) {
    try {
        check_dataset_stop(options.stop);
        const bool slicing_only = stage == DatasetStage::Preprocess;
        const bool assembling = stage == DatasetStage::Assemble;
        const bool load_models = stage == DatasetStage::All;
        // ---- 参数校验 ----
        if (options.dataset_dir.empty()) {
            return std::unexpected("build_dataset: dataset_dir 为空");
        }
        const bool explicit_multispeaker = !options.speaker_root.empty() || !options.speaker_manifest.empty();
        if (options.single_speaker_id < 0 || options.single_speaker_id >= kOfficialSpkEmbedDim)
            return std::unexpected("build_dataset: 单说话人 ID 需要在 0 到 109 之间");
        if (!assembling) {
            const int input_modes = static_cast<int>(!options.wavs.empty()) +
                                    static_cast<int>(!options.input_dir.empty()) +
                                    static_cast<int>(!options.speaker_root.empty()) +
                                    static_cast<int>(!options.speaker_manifest.empty());
            if (input_modes != 1) {
                return std::unexpected(
                    "build_dataset: wavs / input_dir / speaker_root / speaker_manifest 必须且只能给一个");
            }
        }
        if (options.n_process < 0) {
            return std::unexpected("build_dataset: n_process 不能为负（0=自动）");
        }
        if (load_models && options.directml_adapter < 0 &&
            (options.hubert_weights.empty() || options.hubert_config.empty())) {
            return std::unexpected("build_dataset: hubert_weights / hubert_config 未设置");
        }
        if (options.version != "v1" && options.version != "v2") {
            return std::unexpected("build_dataset: version 只支持 \"v1\"/\"v2\"，收到 " +
                                   options.version);
        }
        if (options.sample_rate <= 0 || options.sample_rate % 100 != 0) {
            return std::unexpected(std::format(
                "build_dataset: sample_rate 必须是 100 的整数倍（帧率 100Hz），收到 {}",
                options.sample_rate));
        }
        if (options.official_slicer) {
            // 官方模式：忽略 min_seconds/max_seconds，改用 preprocess.py 的 chunk 参数。
            if (!(options.official_per_seconds > 0.0) ||
                !(options.official_overlap_seconds >= 0.0) ||
                !(options.official_overlap_seconds < options.official_per_seconds) ||
                !(options.official_tail_seconds > 0.0)) {
                return std::unexpected(std::format(
                    "build_dataset: official_slicer 的 chunk 参数非法（per={}, overlap={}, tail={}；"
                    "要求 per>overlap>=0 且 tail>0）",
                    options.official_per_seconds, options.official_overlap_seconds,
                    options.official_tail_seconds));
            }
        } else if (!(options.min_seconds > 0.0) || options.max_seconds < options.min_seconds) {
            return std::unexpected(std::format(
                "build_dataset: 段长参数非法（min_seconds={}, max_seconds={}）",
                options.min_seconds, options.max_seconds));
        }
        if (options.max_seconds_total < 0) {
            return std::unexpected("build_dataset: max_seconds_total 不能为负");
        }
        const bool use_rmvpe = options.if_f0 && options.f0_method == "rmvpe";
        if (options.if_f0 && !use_rmvpe && options.f0_method != "pm") {
            return std::unexpected("build_dataset: f0_method 只支持 rmvpe / pm");
        }
        if (load_models && use_rmvpe && options.rmvpe_weights.empty()) {
            return std::unexpected("build_dataset: RMVPE 需要 rmvpe_weights");
        }

        const bool use_v1 = options.version != "v2";
        const int64_t hubert_dim = use_v1 ? 256 : 768;
        if (options.official_slicer) {
            emit_log(log, kLogInfo,
                     std::format("[dataset] 目标 {} Hz / {} 特征 / official_slicer=true"
                                 "（per={:.2f}s overlap={:.2f}s tail={:.2f}s，忽略 min/max 段长）"
                                 " / wav {} 个 / device={}",
                                 options.sample_rate, options.version, options.official_per_seconds,
                                 options.official_overlap_seconds, options.official_tail_seconds,
                                 explicit_multispeaker ? std::string("（多说话人）")
                                                       : std::to_string(options.wavs.size()),
                                 options.device.str()));
        } else {
            emit_log(log, kLogInfo,
                     std::format("[dataset] 目标 {} Hz / {} 特征 / 段长 {:.1f}~{:.1f}s / wav {} 个 / "
                                 "device={}",
                                 options.sample_rate, options.version, options.min_seconds,
                                 options.max_seconds,
                                 explicit_multispeaker ? std::string("（多说话人）")
                                                       : std::to_string(options.wavs.size()),
                                 options.device.str()));
        }
        emit_log(log, kLogVerbose,
                 std::format("[dataset] 初始进度快照：stage='{}' done={} total={} fraction={:.3f}"
                             "（进度只读，实际进度走日志回调）",
                             progress.stage, progress.done, progress.total, progress.fraction));
        emit_log(log, kLogVerbose,
                 std::format("[dataset] seed={}（当前构建过程无随机步骤，预留）", options.seed));

        // ---- 输出目录 ----
        const auto stage_root = rvc::core::utf8_path(options.dataset_dir);
        std::optional<DatasetStageDirectory> stage_output;
        if (!load_models || options.publish_snapshot) {
            std::filesystem::create_directories(stage_root);
            stage_output.emplace(stage_root / (slicing_only ? "preprocessed" : "dataset"), options.overwrite);
        }
        if (load_models && stage_output) {
            stage_dependencies["combined"] = true;
            stage_dependencies["preprocessed"] = stage_revision(read_stage_record(stage_root / "preprocessed"));
        }
        const auto dataset_dir = stage_output ? stage_output->work() : stage_root;
        const auto manifest_path = dataset_dir / "manifest.json";
        const auto feats_dir = dataset_dir / "feats";
        std::error_code error_code;
        std::filesystem::create_directories(dataset_dir, error_code);
        if (error_code) {
            return std::unexpected("build_dataset: 无法创建输出目录 " + to_utf8(dataset_dir) +
                                   "：" + error_code.message());
        }
        if (std::filesystem::exists(manifest_path) || std::filesystem::exists(feats_dir)) {
            if (!options.overwrite) {
                return std::unexpected(
                    "build_dataset: 输出目录已有 manifest/feats，设置 overwrite=true 重建：" +
                    to_utf8(dataset_dir));
            }
            std::filesystem::remove(manifest_path, error_code);
            std::filesystem::remove_all(feats_dir, error_code);
            if (error_code) {
                return std::unexpected("build_dataset: 清理旧数据失败：" + error_code.message());
            }
        }
        std::filesystem::create_directories(feats_dir, error_code);
        if (error_code) {
            return std::unexpected("build_dataset: 无法创建 feats 目录：" + error_code.message());
        }

        std::unique_ptr<rvc::models::HubertModel> hubert;
        std::unique_ptr<rvc::models::Rmvpe> rmvpe;
        std::shared_ptr<rvc::models::dml::DmlBackend> dml;
        const bool normalize_hubert = load_models && normalize_dataset_hubert_input(options);
        if (load_models) {
            emit_log(log, kLogInfo, "[dataset] 加载 HuBERT 模型 ...");
            check_dataset_stop(options.stop);
            dml = load_dataset_directml(options, true, use_rmvpe, log);
            if (!dml) hubert = load_dataset_hubert(options);
            if (use_rmvpe) {
                check_dataset_stop(options.stop);
                emit_log(log, kLogInfo, "[dataset] 加载 RMVPE 模型 ...");
                rmvpe = load_dataset_rmvpe(options);
            }
        }

        // ---- mel 参数（数据集与训练循环共用同一套口径，P0-3）----
        const rvc::train::MelParams mel_params =
            rvc::train::training_mel_params_for_sample_rate(options.sample_rate);
        emit_log(log, kLogInfo,
                 std::format("[dataset] mel 口径（官方 mel_processing.py，center=False）：n_fft={} "
                             "win={} hop={} n_mels={} fmin={} fmax={} → 帧数=floor(N/hop)",
                             mel_params.n_fft, mel_params.win_length, mel_params.hop_length,
                             mel_params.n_mels, mel_params.fmin, mel_params.fmax));

        // ---- 逐 wav：预处理 → 切段/chunk → 提特征 ----
        Manifest manifest;
        manifest.sample_rate = options.sample_rate;
        manifest.if_f0 = options.if_f0;
        manifest.f0_method = options.f0_method;
        manifest.feature_version = options.version;
        manifest.hubert_dim = hubert_dim;
        manifest.mel = MelManifest{mel_params.n_fft, mel_params.hop_length, mel_params.win_length,
                                   mel_params.n_mels, mel_params.fmin, mel_params.fmax,
                                   /*center=*/false};
        manifest.highpass = options.highpass;
        manifest.normalize = options.normalize;
        manifest.official_slicer = options.official_slicer;
        manifest.official_per_seconds = options.official_per_seconds;
        manifest.official_overlap_seconds = options.official_overlap_seconds;
        manifest.official_tail_seconds = options.official_tail_seconds;

        int64_t total_frames = 0;
        double total_seconds = 0.0;
        int skipped = 0;
        bool limit_reached = false;

        // 一个 chunk 在官方布局里的定位信息（0_gt_wavs 等产物命名 / filelist 组装用）：
        //   官方命名规则（webui.py:1172-1204 + tools/multispeaker.py）：
        //     单说话人 <input_index>_<chunk_index>；多说话人 <output_key>_<chunk_index>。
        struct ChunkMeta {
            size_t staged_index = 0;      // 分阶段 assemble：hubert/pitch 暂存文件的序号
            int64_t chunk_index = 0;      // 该输入音频内的 chunk 序号（官方命名后半段）
            int64_t repeat_index = 0;     // 多说话人 repeat 展开序号（官方 filelist 重复行；只在 0 时写产物）
            int64_t repeat = 1;           // repeat 总次数（官方 filelist 行重复次数）
            std::string output_key;       // 多说话人官方 output_key（单说话人为空）
            std::string speaker_name;     // 多说话人名称（filelist 第 6 字段）
            std::string prefix;           // 官方产物名前缀（单说话人=input 序号，多说话人=output_key）
        };
        // 需要 abort 整个构建的致命错误（官方布局写盘失败不应该被当成"跳过 chunk"）。
        std::optional<std::string> fatal_error;
        // 官方布局产物写出器（options.emit_official_layout；一键/组装阶段统一在 process_chunk 里流式写
        // 0_gt_wavs/1_16k_wavs/2a_f0/2b-f0nsf/3_feature*，最后 finish 写 filelist.txt/config.json）。
        std::unique_ptr<OfficialLayoutWriter> official_writer;
        using RepeatedChunk = std::tuple<std::string, int64_t, std::string, int64_t>;
        std::map<RepeatedChunk, size_t> first_features;

        // 处理一个训练 chunk（目标采样率、预处理后的 float32 音频）：提特征 + 落盘 + 记 manifest。
        // 所有异常/无效输入只跳过当前 chunk，不中断整个构建。
        const auto process_chunk = [&](const Tensor& chunk_audio, const std::string& wav,
                                       int64_t speaker_id, const ChunkMeta& meta) {
            check_dataset_stop(options.stop);
            const double chunk_rms = compute_rms(chunk_audio);
            try {
                const auto segment_index = manifest.samples.size();
                const auto relative = std::format("feats/{}", staged_segment_name(segment_index));
                const RepeatedChunk key{wav, speaker_id, meta.prefix, meta.chunk_index};
                if (!slicing_only && meta.repeat_index > 0) {
                    const auto first = first_features.find(key);
                    if (first != first_features.end()) {
                        auto entry = manifest.samples.at(first->second);
                        std::filesystem::copy_file(staged_segment(feats_dir, first->second),
                            staged_segment(feats_dir, segment_index), std::filesystem::copy_options::overwrite_existing);
                        entry.feats = relative;
                        entry.repeat_index = meta.repeat_index;
                        total_frames += entry.spec_frames;
                        total_seconds += entry.duration;
                        manifest.samples.push_back(std::move(entry));
                        return;
                    }
                }
                const double duration = static_cast<double>(chunk_audio.numel()) / options.sample_rate;
                ManifestEntry entry;
                entry.feats = relative;
                entry.src = wav;
                entry.duration = duration;
                entry.rms = chunk_rms;
                entry.speaker_id = speaker_id;
                entry.audio_shape = {chunk_audio.numel()};
                entry.repeat = meta.repeat;
                entry.repeat_index = meta.repeat_index;
                entry.chunk_index = meta.chunk_index;
                entry.output_key = meta.output_key;
                if (slicing_only) {
                    auto saved = save_feature_file(staged_segment(feats_dir, segment_index), {{"audio", chunk_audio}});
                    if (!saved) throw std::runtime_error(saved.error());
                    manifest.samples.push_back(std::move(entry));
                    total_seconds += duration;
                    return;
                }
                // 官方布局要写 1_16k_wavs（= 特征提取的 16k 输入），assemble 阶段也要补算。
                Tensor audio16;
                if (!assembling || official_writer) {
                    audio16 = dataset_value(resample_tensor(chunk_audio, options.sample_rate, 16000));
                }
                auto spec = compute_log_mel(chunk_audio, mel_params);
                auto hubert_features = assembling
                    ? dataset_value(load_feature_file(staged_segment(stage_root / "hubert", meta.staged_index))).at("hubert")
                    : extract_dataset_hubert(hubert.get(), dml.get(), audio16, use_v1, normalize_hubert);
                // 官方 3_feature*.npy 是**未对齐截断**的完整 HuBERT 帧（extract_hubert_feature.py:136-138），
                // 与训练时按 min(hubert*2, spec) 截断不同；写官方产物用完整帧，保证官方 train.py 重新对齐口径一致。
                const Tensor full_hubert = hubert_features;
                Tensor f0;
                Tensor pitch;
                Tensor pitchf;
                if (options.if_f0) {
                    std::vector<float> f0_values;
                    if (assembling) {
                        const auto stored = dataset_value(load_feature_file(staged_segment(stage_root / "pitch", meta.staged_index)));
                        f0_values = rvc::core::to_vector(stored.at("f0"));
                    } else {
                        f0_values = extract_dataset_f0(rmvpe.get(), dml.get(), audio16);
                    }
                    const bool any_voiced =
                        std::any_of(f0_values.begin(), f0_values.end(),
                                    [](float value) { return value > 0.0F; });
                    if (!any_voiced) {
                        ++skipped;
                        emit_log(log, kLogWarn,
                                 std::format("[dataset] 跳过 chunk（f0 全 0，无浊音）：{}", wav));
                        return;
                    }
                    const auto pitch_pair = rvc::train::pitch_from_f0(f0_values);
                    // f0 = 插值后的 f0（Hz）；pitch = 1..255 粗量化；pitchf 与 f0 相同。
                    f0 = pitch_pair.fine.squeeze(0).squeeze(0).contiguous();
                    pitch = pitch_pair.coarse.squeeze(0).squeeze(0).contiguous();
                    pitchf = f0.clone();
                } else {
                    f0 = torch::empty({0}, torch::TensorOptions().dtype(torch::kFloat32));
                    pitch = torch::empty({0}, torch::TensorOptions().dtype(torch::kInt64));
                    pitchf = torch::empty({0}, torch::TensorOptions().dtype(torch::kFloat32));
                }
                // 官方 2a_f0/2b-f0nsf 是**未对齐截断**的完整 100Hz 序列（extract_f0.py:141-156），
                // 写官方产物用完整序列；随后再按训练口径截断。
                const Tensor full_pitch = pitch;
                const Tensor full_f0 = f0;

                // ---- 对齐：hubert 帧 × 2 == T100（不足截断到偶数帧）----
                int64_t t100 = spec.size(1);
                if (options.if_f0) {
                    t100 = std::min(t100, f0.size(0));
                }
                t100 = std::min(t100, hubert_features.size(0) * 2);
                t100 = (t100 / 2) * 2;
                if (t100 <= 0) {
                    ++skipped;
                    emit_log(log, kLogWarn, "[dataset] 跳过 chunk（对齐后无帧）：" + wav);
                    return;
                }
                hubert_features = hubert_features.narrow(0, 0, t100 / 2).contiguous();
                spec = spec.narrow(1, 0, t100).contiguous();
                if (options.if_f0) {
                    f0 = f0.narrow(0, 0, t100).contiguous();
                    pitch = pitch.narrow(0, 0, t100).contiguous();
                    pitchf = pitchf.narrow(0, 0, t100).contiguous();
                }

                // ---- 有效性 ----
                if (!tensor_is_finite(hubert_features) || !tensor_is_finite(spec) ||
                    (options.if_f0 && (!tensor_is_finite(f0) || !tensor_is_finite(pitchf)))) {
                    ++skipped;
                    emit_log(log, kLogWarn, "[dataset] 跳过 chunk（特征含 NaN/Inf）：" + wav);
                    return;
                }

                // ---- 落盘 ----
                const std::vector<std::pair<std::string, Tensor>> tensors = {
                    {"hubert", hubert_features},
                    {"f0", f0},
                    {"pitch", pitch},
                    {"pitchf", pitchf},
                    {"spec", spec},
                    // T-6b：GAN 判别器的 real 输入（该 chunk 预处理后 48k 单声道波形）。
                    {"audio", chunk_audio},
                };
                auto saved = save_feature_file(staged_segment(feats_dir, segment_index), tensors);
                if (!saved) {
                    ++skipped;
                    if (assembling) throw std::runtime_error(saved.error());
                    return;
                }

                // ---- 官方布局产物（0_gt_wavs/1_16k_wavs/2a_f0/2b-f0nsf/3_feature*）----
                // repeat>1 时官方只在 filelist 里重复行（webui.py:1242），产物文件只写一遍；
                // 因此只在 repeat_index==0 时写产物，artifact.repeat 记录行重复次数。
                if (official_writer && meta.repeat_index == 0) {
                    OfficialArtifact artifact;
                    artifact.name = meta.prefix + "_" + std::to_string(meta.chunk_index);
                    artifact.audio = chunk_audio;
                    artifact.audio16k = audio16;
                    artifact.hubert = full_hubert;
                    artifact.pitch = full_pitch;
                    artifact.f0 = full_f0;
                    artifact.speaker_id = speaker_id;
                    artifact.speaker_name = meta.speaker_name;
                    artifact.repeat = std::max<int64_t>(1, meta.repeat);
                    const auto added = official_writer->add(artifact);
                    if (!added) {
                        fatal_error = "官方布局写出失败：" + added.error();
                        throw std::runtime_error(*fatal_error);
                    }
                }

                entry.hubert_frames = hubert_features.size(0);
                entry.spec_frames = t100;
                if (meta.repeat > 1 && meta.repeat_index == 0) first_features[key] = segment_index;
                manifest.samples.push_back(std::move(entry));
                total_frames += t100;
                total_seconds += duration;
                emit_log(log, kLogVerbose,
                         std::format("[dataset] segment {:06d}：{:.2f}s  hubert={}  spec={}  {}",
                                     segment_index, duration, format_shape(hubert_features),
                                     format_shape(spec),
                                     options.if_f0
                                         ? std::format("f0={} pitch={} pitchf={} rms={:.4f}",
                                                       format_shape(f0), format_shape(pitch),
                                                       format_shape(pitchf), chunk_rms)
                                         : std::format("(if_f0=false) rms={:.4f}", chunk_rms)));
            } catch (const std::exception& error) {
                if (fatal_error) {
                    throw;
                }
                if (!load_models) throw;
                ++skipped;
                emit_log(log, kLogWarn,
                         std::format("[dataset] 跳过 chunk（{} 的特征提取异常）：{}", wav,
                                     error.what()));
            }
        };

        // 输入清单：单说话人 = options.wavs / options.input_dir（sid=0 / repeat=1；官方
        // webui.py:2262-2266「输入训练文件夹路径」等价于 input_dir）；
        // 多说话人 = scan_multispeaker_root 的结果（每条音频带 speaker_id，repeat 为过采样倍数，
        // 与官方 tools/multispeaker.py / multispeaker_manifest.json 的字段语义一致）。
        struct InputEntry {
            std::string path;
            int64_t speaker_id = 0;
            int64_t repeat = 1;
            std::string output_key;  // 多说话人官方 output_key（官方产物命名用；单说话人为空）
        };
        std::vector<InputEntry> input_entries;
        std::optional<MultispeakerManifest> multispeaker_source;
        if (assembling) {
            manifest.multispeaker = preprocessed->multispeaker;
            manifest.speakers = preprocessed->speakers;
        } else if (explicit_multispeaker) {
            auto scanned = options.speaker_manifest.empty() ? scan_multispeaker_root(options.speaker_root)
                                                            : read_multispeaker_manifest(options.speaker_manifest);
            if (!scanned) {
                return std::unexpected("build_dataset: " + scanned.error());
            }
            multispeaker_source = std::move(*scanned);
            input_entries.reserve(multispeaker_source->entries.size());
            int64_t repeat_total = 0;
            for (const auto& entry : multispeaker_source->entries) {
                input_entries.push_back(
                    InputEntry{entry.path, entry.speaker_id, entry.repeat, entry.output_key});
                repeat_total += entry.repeat;
            }
            manifest.multispeaker = true;
            manifest.speakers = multispeaker_source->speakers;
            emit_log(log, kLogInfo,
                     std::format("[dataset] 多说话人：{} 个说话人 / {} 个音频 / repeat 总权重 {}（过采样）",
                                 manifest.speakers.size(), input_entries.size(), repeat_total));
            for (const auto& speaker : manifest.speakers) {
                const auto count = std::count_if(
                    input_entries.begin(), input_entries.end(),
                    [&speaker](const InputEntry& entry) { return entry.speaker_id == speaker.id; });
                emit_log(log, kLogVerbose,
                         std::format("[dataset] 说话人 {}（{}）：{} 个音频", speaker.id, speaker.name,
                                     count));
            }
        } else {
            std::vector<std::string> single_wavs = options.wavs;
            if (!options.input_dir.empty()) {
                auto collected =
                    collect_input_directory(options.input_dir, options.input_dir_recursive);
                if (!collected) {
                    return std::unexpected("build_dataset: " + collected.error());
                }
                if (collected->empty()) {
                    return std::unexpected(
                        "build_dataset: 输入素材目录没有受支持的音频：" + options.input_dir);
                }
                emit_log(log, kLogInfo,
                         std::format("[dataset] 单说话人素材目录：{} 个音频（recursive={}；"
                                     "官方 webui.py:2262-2266）",
                                     collected->size(), options.input_dir_recursive));
                single_wavs = std::move(*collected);
            }
            input_entries.reserve(single_wavs.size());
            for (const auto& wav : single_wavs) {
                input_entries.push_back(InputEntry{wav, options.single_speaker_id, 1, std::string{}});
            }
        }

        // —— 官方布局产物写出器（emit_official_layout；一键 All / assemble 阶段生效）——
        // 产物写在 experiment_dir（分阶段时是工作目录），filelist.txt 里记 filelist_root
        // （分阶段时是最终 rename 后的目录），保证官方 train.py 读到的绝对路径有效。
        if (options.emit_official_layout && !slicing_only) {
            OfficialLayoutOptions layout;
            layout.experiment_dir = to_utf8(dataset_dir);
            if (stage_output) {
                layout.filelist_root = to_utf8(stage_output->destination());
            }
            layout.sample_rate = options.sample_rate;
            layout.version = options.version;
            layout.if_f0 = options.if_f0;
            layout.multispeaker = manifest.multispeaker;
            layout.speakers = manifest.speakers;
            layout.config_template = options.official_config_template;
            auto created = OfficialLayoutWriter::create(layout);
            if (!created) {
                return std::unexpected("build_dataset: " + created.error());
            }
            official_writer = std::move(*created);
            emit_log(log, kLogInfo,
                     std::format("[dataset] 官方布局产物：{}（0_gt_wavs/1_16k_wavs/2a_f0/2b-f0nsf/"
                                 "3_feature{} + filelist.txt，字段照 webui.py:1169-1273）",
                                 to_utf8(dataset_dir), use_v1 ? 256 : 768));
        } else if (options.emit_official_layout && slicing_only) {
            emit_log(log, kLogInfo,
                     "[dataset] 官方布局产物延后到 assemble/一键阶段（预处理阶段只产私有清单）");
        }

        // speaker_id → 名称（filelist 第 6 字段 / 官方产物命名）。
        const auto speaker_name_of = [&manifest](int64_t speaker_id) -> std::string {
            for (const auto& speaker : manifest.speakers) {
                if (speaker.id == speaker_id) {
                    return speaker.name;
                }
            }
            return {};
        };
        // 官方产物名前缀：单说话人 = 输入序号（官方 preprocess.py:144-147 output_key=str(idx)）；
        // 多说话人 = 官方 output_key（官方 preprocess.py:170-174 manifest entry）。
        const auto artifact_prefix = [](size_t input_index, bool multispeaker,
                                        const std::string& output_key) -> std::string {
            if (!multispeaker) {
                return std::to_string(input_index);
            }
            if (!output_key.empty()) {
                return output_key;
            }
            return std::format("in{:04d}", input_index);
        };

        // —— assemble（分阶段）：预处理清单 → 逐样本（repeat 已展开）组装；
        //    官方产物只在 repeat_index==0 写出（repeat 由 filelist 重复行表达）。
        if (assembling) {
            // 预处理清单按「输入音频 → repeat → chunk」顺序写入，按 src 首次出现编号即可还原
            // 官方单说话人命名里的 input_index。
            std::map<std::string, int64_t> input_index_by_src;
            for (const auto& entry : preprocessed->samples) {
                if (!input_index_by_src.contains(entry.src)) {
                    input_index_by_src.emplace(entry.src,
                                               static_cast<int64_t>(input_index_by_src.size()));
                }
            }
            // 旧预处理清单没有 chunk_index/repeat 元数据：退回「每个 src 递增计数」命名（旧数据兼容）。
            const bool has_chunk_meta =
                std::any_of(preprocessed->samples.begin(), preprocessed->samples.end(),
                            [](const ManifestEntry& entry) {
                                return entry.chunk_index != 0 || entry.repeat_index != 0 ||
                                       entry.repeat != 1;
                            });
            std::map<std::string, int64_t> fallback_counters;
            for (size_t index = 0; index < preprocessed->samples.size(); ++index) {
                check_dataset_stop(options.stop);
                const auto& entry = preprocessed->samples[index];
                ChunkMeta meta;
                meta.staged_index = index;
                meta.repeat_index = entry.repeat_index;
                meta.repeat = std::max<int64_t>(1, entry.repeat);
                meta.output_key = entry.output_key;
                meta.speaker_name = speaker_name_of(entry.speaker_id);
                const auto found = input_index_by_src.find(entry.src);
                const size_t input_index =
                    found == input_index_by_src.end() ? 0 : static_cast<size_t>(found->second);
                meta.prefix =
                    artifact_prefix(input_index, manifest.multispeaker, entry.output_key);
                if (has_chunk_meta) {
                    meta.chunk_index = entry.chunk_index;
                } else {
                    meta.chunk_index = fallback_counters[entry.src]++;
                }
                const auto tensors = dataset_value(load_feature_file(
                    staged_segment(stage_root / "preprocessed" / "feats", index)));
                process_chunk(tensors.at("audio"), entry.src, entry.speaker_id, meta);
            }
        }

        // —— 并行/串行预处理（官方 preprocess.py 多进程的 std::thread 等价物）——
        // 串行路径（n_process=1）保持原有逐输入流程（历史回归口径不变）；
        // 并行路径按窗口并行「解码+重采样+高通+Slicer2/chunk+norm_write」，再按输入顺序串行
        // 提特征/落盘（模型推理保持单线程，与官方单卡单进程一致）。
        const int process_count = resolve_process_count(options.n_process);
        emit_log(log, kLogInfo,
                 std::format("[dataset] 预处理并行：{} 线程（n_process={}；官方 webui.py:2207-2214 "
                             "np7 默认 ceil(n_cpu/1.5)，0=自动、1=串行）",
                             process_count, options.n_process));
        const auto wav_total = static_cast<int>(input_entries.size());
        if (process_count > 1 && !input_entries.empty()) {
            // ---- 并行路径：窗口内并行预处理（官方 preprocess.py 多进程等价物）----
            struct PreparedInput {
                std::vector<Tensor> chunks;
                std::vector<std::pair<int, std::string>> messages;
                int skipped = 0;
            };
            const auto prepare_input = [&](const std::string& wav) -> PreparedInput {
                PreparedInput prepared;
                auto loaded = load_audio_at(wav, options.sample_rate);
                if (!loaded) {
                    prepared.skipped = 1;
                    prepared.messages.emplace_back(kLogWarn,
                                                   "[dataset] 跳过（" + wav + "）：" + loaded.error());
                    return prepared;
                }
                if (!tensor_is_finite(*loaded)) {
                    prepared.skipped = 1;
                    prepared.messages.emplace_back(kLogWarn, "[dataset] 跳过（音频含 NaN/Inf）：" + wav);
                    return prepared;
                }
                if (options.official_slicer) {
                    auto highpassed =
                        apply_highpass_float64(*loaded, options.sample_rate, options.highpass);
                    if (!highpassed) {
                        prepared.skipped = 1;
                        prepared.messages.emplace_back(kLogWarn, "[dataset] 跳过（" + wav +
                                                                      "）：" + highpassed.error());
                        return prepared;
                    }
                    prepared.messages.emplace_back(
                        kLogVerbose,
                        std::format("[dataset] 预处理完成（official：仅高通 highpass={}）：samples={}",
                                    options.highpass, highpassed->numel()));
                    auto slices = slicer2_slices(*highpassed, options.sample_rate);
                    if (!slices) {
                        prepared.skipped = 1;
                        prepared.messages.emplace_back(
                            kLogWarn, "[dataset] 跳过（" + wav + "）：" + slices.error());
                        return prepared;
                    }
                    prepared.messages.emplace_back(
                        kLogVerbose,
                        std::format("[dataset] Slicer2 切出 {} 个 slice（threshold=-42dB, "
                                    "min_length=1500ms, min_interval=400ms, hop=15ms, "
                                    "max_sil_kept=500ms）",
                                    slices->size()));
                    for (size_t slice_index = 0; slice_index < slices->size(); ++slice_index) {
                        const Segment& slice = (*slices)[slice_index];
                        const auto chunks =
                            official_chunks(slice, options.sample_rate,
                                            options.official_per_seconds,
                                            options.official_overlap_seconds,
                                            options.official_tail_seconds);
                        prepared.messages.emplace_back(
                            kLogVerbose,
                            std::format("[dataset] slice {}：{:.2f}s，chunk 循环切出 {} 个 chunk",
                                        slice_index,
                                        static_cast<double>(slice.length) / options.sample_rate,
                                        chunks.size()));
                        for (const Segment& chunk : chunks) {
                            const Tensor chunk64 = highpassed->narrow(0, chunk.start, chunk.length);
                            auto normalized = normalize_chunk_float32(chunk64);
                            if (!normalized) {
                                ++prepared.skipped;
                                prepared.messages.emplace_back(
                                    kLogWarn, "[dataset] 跳过 chunk（norm_write 拒绝：" + wav +
                                                  "）：" + normalized.error());
                                continue;
                            }
                            prepared.chunks.push_back(*normalized);
                        }
                    }
                } else {
                    auto preprocessed = apply_rvc_preprocess(*loaded, options.sample_rate,
                                                             options.highpass, options.normalize);
                    if (!preprocessed) {
                        prepared.skipped = 1;
                        prepared.messages.emplace_back(
                            kLogWarn, "[dataset] 跳过（" + wav + "）：" + preprocessed.error());
                        return prepared;
                    }
                    const Tensor audio_samples = *preprocessed;
                    prepared.messages.emplace_back(
                        kLogVerbose,
                        std::format("[dataset] 预处理完成：highpass={} normalize={} samples={}",
                                    options.highpass, options.normalize, audio_samples.numel()));
                    int64_t dropped_samples = 0;
                    const auto segments =
                        split_segments(audio_samples, options.sample_rate, options.min_seconds,
                                       options.max_seconds, &dropped_samples);
                    if (segments.empty()) {
                        prepared.skipped = 1;
                        prepared.messages.emplace_back(
                            kLogWarn,
                            std::format("[dataset] 跳过（{:.2f}s，短于最短段长）：{}",
                                        static_cast<double>(audio_samples.numel()) /
                                            options.sample_rate,
                                        wav));
                        return prepared;
                    }
                    if (dropped_samples > 0) {
                        ++prepared.skipped;
                        prepared.messages.emplace_back(
                            kLogVerbose,
                            std::format("[dataset] 丢弃过短尾段 {:.2f}s：{}",
                                        static_cast<double>(dropped_samples) / options.sample_rate,
                                        wav));
                    }
                    prepared.messages.emplace_back(
                        kLogVerbose,
                        std::format("[dataset] 切出 {} 段（10ms RMS 低能量点）", segments.size()));
                    for (const Segment& segment : segments) {
                        prepared.chunks.push_back(
                            audio_samples.narrow(0, segment.start, segment.length).clone());
                    }
                }
                return prepared;
            };
            const size_t window_size = static_cast<size_t>(std::max(1, process_count));
            for (size_t window_begin = 0; window_begin < input_entries.size() && !limit_reached;
                 window_begin += window_size) {
                check_dataset_stop(options.stop);
                const size_t window_end =
                    std::min(input_entries.size(), window_begin + window_size);
                const size_t window_count = window_end - window_begin;
                std::vector<PreparedInput> prepared(window_count);
                parallel_for(window_count, process_count, [&](size_t offset) {
                    if (options.stop.stop_requested()) return;
                    prepared[offset] = prepare_input(input_entries[window_begin + offset].path);
                });
                for (size_t offset = 0; offset < window_count && !limit_reached; ++offset) {
                    check_dataset_stop(options.stop);
                    const size_t wav_index = window_begin + offset;
                    const InputEntry& current_input = input_entries[wav_index];
                    const std::string& wav = current_input.path;
                    PreparedInput& current = prepared[offset];
                    emit_log(log, kLogInfo,
                             std::format("[dataset] 音频 {}/{}：{}", wav_index + 1, wav_total, wav));
                    for (const auto& [level, message] : current.messages) {
                        emit_log(log, level, message);
                    }
                    skipped += current.skipped;
                    const int64_t repeat = std::max<int64_t>(1, current_input.repeat);
                    const std::string prefix = artifact_prefix(
                        wav_index, manifest.multispeaker, current_input.output_key);
                    for (int64_t repeat_index = 0; repeat_index < repeat && !limit_reached;
                         ++repeat_index) {
                        if (repeat > 1) {
                            emit_log(log, kLogVerbose,
                                     std::format("[dataset] 过采样 repeat {}/{}（speaker {}）：{}",
                                                 repeat_index + 1, repeat,
                                                 current_input.speaker_id, wav));
                        }
                        int64_t chunk_counter = 0;
                        for (const Tensor& chunk : current.chunks) {
                            if (options.max_seconds_total > 0 &&
                                total_seconds >= static_cast<double>(options.max_seconds_total)) {
                                limit_reached = true;
                                emit_log(log, kLogInfo,
                                         std::format("[dataset] 达到 max_seconds_total={}s，停止",
                                                     options.max_seconds_total));
                                break;
                            }
                            ChunkMeta meta;
                            meta.chunk_index = chunk_counter++;
                            meta.repeat_index = repeat_index;
                            meta.repeat = repeat;
                            meta.output_key = current_input.output_key;
                            meta.speaker_name = speaker_name_of(current_input.speaker_id);
                            meta.prefix = prefix;
                            process_chunk(chunk, wav, current_input.speaker_id, meta);
                        }
                    }
                }
            }
        } else {
        for (size_t wav_index = 0; wav_index < input_entries.size() && !limit_reached; ++wav_index) {
            check_dataset_stop(options.stop);
            const InputEntry& current_input = input_entries[wav_index];
            const std::string& wav = current_input.path;
            emit_log(log, kLogInfo,
                     std::format("[dataset] 音频 {}/{}：{}", wav_index + 1, wav_total, wav));
            const std::string official_prefix = artifact_prefix(
                wav_index, manifest.multispeaker, current_input.output_key);
            for (int64_t repeat_index = 0; repeat_index < current_input.repeat && !limit_reached;
                 ++repeat_index) {
                if (current_input.repeat > 1) {
                    emit_log(log, kLogVerbose,
                             std::format("[dataset] 过采样 repeat {}/{}（speaker {}）：{}",
                                         repeat_index + 1, current_input.repeat,
                                         current_input.speaker_id, wav));
                }
            int64_t chunk_counter = 0;
            auto loaded = load_audio_at(wav, options.sample_rate);
            if (!loaded) {
                ++skipped;
                emit_log(log, kLogWarn, "[dataset] 跳过（" + wav + "）：" + loaded.error());
                continue;
            }
            if (!tensor_is_finite(*loaded)) {
                ++skipped;
                emit_log(log, kLogWarn, "[dataset] 跳过（音频含 NaN/Inf）：" + wav);
                continue;
            }

            if (options.official_slicer) {
                // ---- 官方 preprocess.py：整段高通（不归一化）→ Slicer2 → chunk 循环 → 每 chunk norm_write ----
                auto highpassed =
                    apply_highpass_float64(*loaded, options.sample_rate, options.highpass);
                if (!highpassed) {
                    ++skipped;
                    emit_log(log, kLogWarn, "[dataset] 跳过（" + wav + "）：" + highpassed.error());
                    continue;
                }
                emit_log(log, kLogVerbose,
                         std::format("[dataset] 预处理完成（official：仅高通 highpass={}）：samples={}",
                                     options.highpass, highpassed->numel()));
                auto slices = slicer2_slices(*highpassed, options.sample_rate);
                if (!slices) {
                    ++skipped;
                    emit_log(log, kLogWarn, "[dataset] 跳过（" + wav + "）：" + slices.error());
                    continue;
                }
                emit_log(log, kLogVerbose,
                         std::format("[dataset] Slicer2 切出 {} 个 slice（threshold=-42dB, "
                                     "min_length=1500ms, min_interval=400ms, hop=15ms, "
                                     "max_sil_kept=500ms）",
                                     slices->size()));
                for (size_t slice_index = 0; slice_index < slices->size() && !limit_reached;
                     ++slice_index) {
                    const Segment& slice = (*slices)[slice_index];
                    const auto chunks = official_chunks(slice, options.sample_rate,
                                                        options.official_per_seconds,
                                                        options.official_overlap_seconds,
                                                        options.official_tail_seconds);
                    emit_log(log, kLogVerbose,
                             std::format("[dataset] slice {}：{:.2f}s，chunk 循环切出 {} 个 chunk",
                                         slice_index,
                                         static_cast<double>(slice.length) / options.sample_rate,
                                         chunks.size()));
                    for (const Segment& chunk : chunks) {
                        if (options.max_seconds_total > 0 &&
                            total_seconds >= static_cast<double>(options.max_seconds_total)) {
                            limit_reached = true;
                            emit_log(log, kLogInfo,
                                     std::format("[dataset] 达到 max_seconds_total={}s，停止",
                                                 options.max_seconds_total));
                            break;
                        }
                        // official_chunks 返回的是整段音频里的绝对区间，直接在 highpassed 上取。
                        const Tensor chunk64 = highpassed->narrow(0, chunk.start, chunk.length);
                        auto normalized = normalize_chunk_float32(chunk64);
                        if (!normalized) {
                            ++skipped;
                            emit_log(log, kLogWarn,
                                     "[dataset] 跳过 chunk（norm_write 拒绝：" + wav + "）：" +
                                         normalized.error());
                            continue;
                        }
                        ChunkMeta meta;
                        meta.chunk_index = chunk_counter++;
                        meta.repeat_index = repeat_index;
                        meta.repeat = std::max<int64_t>(1, current_input.repeat);
                        meta.output_key = current_input.output_key;
                        meta.speaker_name = speaker_name_of(current_input.speaker_id);
                        meta.prefix = official_prefix;
                        process_chunk(*normalized, wav, current_input.speaker_id, meta);
                    }
                }
            } else {
                // ---- 旧路径：整段高通 + 整段峰值归一化 → 10ms RMS 能量切段 ----
                auto preprocessed = apply_rvc_preprocess(*loaded, options.sample_rate,
                                                         options.highpass, options.normalize);
                if (!preprocessed) {
                    ++skipped;
                    emit_log(log, kLogWarn, "[dataset] 跳过（" + wav + "）：" + preprocessed.error());
                    continue;
                }
                const Tensor audio_samples = *preprocessed;
                emit_log(log, kLogVerbose,
                         std::format("[dataset] 预处理完成：highpass={} normalize={} samples={}",
                                     options.highpass, options.normalize,
                                     audio_samples.numel()));
                int64_t dropped_samples = 0;
                const auto segments =
                    split_segments(audio_samples, options.sample_rate, options.min_seconds,
                                   options.max_seconds, &dropped_samples);
                if (segments.empty()) {
                    ++skipped;
                    emit_log(log, kLogWarn,
                             std::format("[dataset] 跳过（{:.2f}s，短于最短段长）：{}",
                                         static_cast<double>(audio_samples.numel()) /
                                             options.sample_rate,
                                         wav));
                    continue;
                }
                if (dropped_samples > 0) {
                    ++skipped;
                    emit_log(log, kLogVerbose,
                             std::format("[dataset] 丢弃过短尾段 {:.2f}s：{}",
                                         static_cast<double>(dropped_samples) /
                                             options.sample_rate,
                                         wav));
                }
                emit_log(log, kLogVerbose,
                         std::format("[dataset] 切出 {} 段（10ms RMS 低能量点）", segments.size()));
                for (const Segment& segment : segments) {
                    if (options.max_seconds_total > 0 &&
                        total_seconds >= static_cast<double>(options.max_seconds_total)) {
                        limit_reached = true;
                        emit_log(log, kLogInfo,
                                 std::format("[dataset] 达到 max_seconds_total={}s，停止",
                                             options.max_seconds_total));
                        break;
                    }
                    ChunkMeta meta;
                    meta.chunk_index = chunk_counter++;
                    meta.repeat_index = repeat_index;
                    meta.repeat = std::max<int64_t>(1, current_input.repeat);
                    meta.output_key = current_input.output_key;
                    meta.speaker_name = speaker_name_of(current_input.speaker_id);
                    meta.prefix = official_prefix;
                    process_chunk(audio_samples.narrow(0, segment.start, segment.length), wav,
                                  current_input.speaker_id, meta);
                }
            }
            }
        }
        }

        if (manifest.samples.empty()) {
            if (official_writer) {
                emit_log(log, kLogWarn,
                         "[dataset] 官方布局产物不写出（没有生成任何样本）");
            }
            return std::unexpected(
                "build_dataset: 没有生成任何样本（所有 wav 都被跳过或长度不满足）");
        }

        // —— 官方布局收口：写 filelist.txt / config.json（字段/路径规则见 official_dataset.hpp）——
        OfficialLayoutSummary official_layout_summary;
        OfficialFilelist mute;
        if (!slicing_only && !options.mute_dir.empty()) {
            const auto root = std::filesystem::absolute(rvc::core::utf8_path(options.mute_dir));
            auto asset = [&](const std::filesystem::path& relative) {
                const auto file = root / relative;
                if (!std::filesystem::is_regular_file(file))
                    throw std::runtime_error("缺少训练静音素材 " + to_utf8(file));
                return to_utf8(file);
            };
            mute.if_f0 = manifest.if_f0;
            mute.multispeaker = manifest.multispeaker;
            OfficialFilelistEntry row;
            row.wav = asset(std::format("0_gt_wavs/mute{}k.wav", manifest.sample_rate / 1000));
            row.hubert = asset(std::format("3_feature{}/mute.npy", manifest.hubert_dim));
            if (mute.if_f0) {
                row.f0 = asset("2a_f0/mute.wav.npy");
                row.f0nsf = asset("2b-f0nsf/mute.wav.npy");
            }
            std::set<int64_t> active;
            for (const auto& entry : manifest.samples) active.insert(entry.speaker_id);
            for (const auto id : active) {
                row.speaker_id = id;
                row.speaker_name = speaker_name_of(id);
                mute.entries.insert(mute.entries.end(), 2, row);
            }
            auto saved = write_official_filelist(to_utf8(dataset_dir / "training_mute.txt"), mute);
            if (!saved) return std::unexpected(saved.error());
            manifest.has_training_mute = true;
        }
        if (official_writer) {
            auto finished = official_writer->finish(mute.entries);
            if (!finished) {
                return std::unexpected("build_dataset: " + finished.error());
            }
            official_layout_summary = std::move(*finished);
            emit_log(log, kLogInfo,
                     std::format("[dataset] 官方布局完成：{} 个 chunk / filelist {} 行 / filelist={}"
                                 "（官方 train.py 可直接读取）",
                                 official_layout_summary.artifacts,
                                 official_layout_summary.filelist_lines,
                                 official_layout_summary.filelist_path));
        }

        check_dataset_stop(options.stop);
        auto written = write_manifest(manifest_path, manifest, slicing_only);
        if (!written) {
            return std::unexpected("build_dataset: " + written.error());
        }

        DatasetSummary summary;
        summary.segments = static_cast<int>(manifest.samples.size());
        summary.seconds = total_seconds;
        summary.skipped = skipped;
        summary.manifest_path = to_utf8(stage_output ? stage_output->destination() / "manifest.json" : manifest_path);
        summary.speaker_count = manifest.multispeaker ? static_cast<int>(manifest.speakers.size()) : 1;
        summary.speakers = manifest.speakers;
        if (official_writer) {
            summary.official_filelist_path = official_layout_summary.filelist_path;
            summary.official_layout_dir = to_utf8(stage_output ? stage_output->destination() : dataset_dir);
        }
        if (manifest.multispeaker && multispeaker_source) {
            // 官方兼容产物：训练目录下再落一份 multispeaker_manifest.json
            // （官方 preprocess.py --manifest / train_index.py 读该文件名）。
            const auto ms_path = dataset_dir / "multispeaker_manifest.json";
            auto ms_written = write_multispeaker_manifest(to_utf8(ms_path), *multispeaker_source);
            if (!ms_written) {
                return std::unexpected("build_dataset: " + ms_written.error());
            }
            summary.multispeaker_manifest_path = to_utf8(stage_output ? stage_output->destination() / ms_path.filename() : ms_path);
        }
        if (assembling && manifest.multispeaker) {
            const auto name = "multispeaker_manifest.json";
            std::filesystem::copy_file(stage_root / "preprocessed" / name, dataset_dir / name);
            summary.multispeaker_manifest_path = to_utf8(stage_output->destination() / name);
        }
        check_dataset_stop(options.stop);
        if (stage_output) stage_output->publish(std::move(stage_dependencies));
        emit_log(log, kLogInfo,
                 std::format("[dataset] 完成：{} 段 / {:.2f}s / 跳过 {} / 共 {} 帧；manifest={}",
                             summary.segments, summary.seconds, summary.skipped, total_frames,
                             summary.manifest_path));
        if (manifest.multispeaker) {
            emit_log(log, kLogInfo,
                     std::format("[dataset] 多说话人完成：{} 个说话人；multispeaker_manifest={}",
                                 manifest.speakers.size(), summary.multispeaker_manifest_path));
        }
        (void)progress;
        return summary;
    } catch (const std::exception& error) {
        return std::unexpected(std::string{"build_dataset 失败："} + error.what());
    }
}

} // namespace

std::expected<DatasetSummary, std::string> build_dataset(
    const DatasetOptions& options, const DatasetProgress& progress, const DatasetLog& log) try {
    if (!options.feature_devices.empty() || !options.pitch_devices.empty())
        return run_dataset_stage(options, DatasetStage::All, log);
    const DatasetDirectoryLock lock(rvc::core::utf8_path(options.dataset_dir), true);
    return build_dataset_impl(options, progress, log, DatasetStage::All, nullptr);
} catch (const std::exception& error) {
    return std::unexpected(error.what());
}

std::expected<bool, std::string> preprocessed_dataset_uses_f0(const std::string& dataset_dir) try {
    return read_staged_preprocess(rvc::core::utf8_path(dataset_dir) / "preprocessed").if_f0;
} catch (const std::exception& error) {
    return std::unexpected(error.what());
}

std::expected<DatasetSummary, std::string> validate_prepared_dataset(const std::string& manifest_path,
                                                                    bool staged) try {
    const auto path = rvc::core::utf8_path(manifest_path);
    const auto directory = path.parent_path();
    const auto parent = directory.parent_path();
    const bool in_stage_directory = path.filename() == "manifest.json" && directory.filename() == "dataset" &&
        (staged || std::filesystem::exists(directory / kStageRecord) ||
         (!std::filesystem::exists(directory / ".rvc-stage.lock") &&
          std::filesystem::is_directory(parent / "preprocessed")));
    const auto lock_root = in_stage_directory ? parent : directory;
    DatasetSummary result;
    if (std::filesystem::is_regular_file(lock_root / ".rvc-stage.lock")) {
        result.read_lock = std::make_shared<DatasetDirectoryLock>(lock_root, false);
    }
    auto input = dataset_value(read_manifest(path));
    if (input.samples.empty()) throw std::runtime_error("训练数据集清单没有特征，请先提取特征");
    result.manifest_path = manifest_path;
    result.segments = static_cast<int>(input.samples.size());
    result.speakers = std::move(input.speakers);
    result.speaker_count = std::max(1, static_cast<int>(result.speakers.size()));
    for (const auto& entry : input.samples) {
        require_stage_artifact(path.parent_path() / rvc::core::utf8_path(entry.feats), "训练特征");
        result.seconds += entry.duration;
    }
    if (in_stage_directory && (staged || std::filesystem::is_directory(parent / "preprocessed"))) {
        const auto record = read_stage_record(directory);
        const auto* combined = record.if_contains("combined");
        if (combined && combined->as_bool()) {
            if (std::filesystem::is_regular_file(parent / "preprocessed" / "manifest.json")) {
                require_stage_revision(record, "preprocessed", stage_revision(read_stage_record(parent / "preprocessed")),
                                       "训练产物已过期，请重新提取特征");
            }
            return result;
        }
        for (const auto* name : {"preprocessed", "hubert", "pitch"}) {
            if (!input.if_f0 && std::string_view(name) == "pitch") continue;
            const auto source = parent / name;
            if (!std::filesystem::is_directory(source)) {
                throw std::runtime_error("分步训练产物不完整，请重新提取特征");
            }
            require_stage_revision(record, name, stage_revision(read_stage_record(source)),
                                   "分步训练产物已过期，请重新提取特征");
        }
    }
    return result;
} catch (const std::exception& error) {
    return std::unexpected(error.what());
}

static std::expected<DatasetSummary, std::string> run_locked_dataset_stage(
    const DatasetOptions& options, DatasetStage stage, const DatasetLog& log) try {
    check_dataset_stop(options.stop);
    const auto root = rvc::core::utf8_path(options.dataset_dir);
    if (stage == DatasetStage::All && (!options.feature_devices.empty() || !options.pitch_devices.empty())) {
        for (const auto part : {DatasetStage::Preprocess, DatasetStage::Pitch, DatasetStage::Hubert}) {
            if (part == DatasetStage::Pitch && !options.if_f0) continue;
            auto result = run_locked_dataset_stage(options, part, log);
            if (!result) return result;
        }
        return run_locked_dataset_stage(options, DatasetStage::Assemble, log);
    }
    if (stage == DatasetStage::All || stage == DatasetStage::Preprocess) {
        return build_dataset_impl(options, {}, log, stage, nullptr);
    }

    const auto source = root / "preprocessed";
    auto input = read_staged_preprocess(source);
    const auto preprocessed_revision = stage_revision(read_stage_record(source));
    if (options.staged_f0_method) {
        input.f0_method = *options.staged_f0_method;
        input.if_f0 = input.f0_method != "none";
    }
    if (options.staged_feature_version) input.feature_version = *options.staged_feature_version;
    if ((input.if_f0 && input.f0_method != "rmvpe" && input.f0_method != "pm") ||
        (input.feature_version != "v1" && input.feature_version != "v2")) {
        throw std::invalid_argument("无效的阶段 F0 方法或 HuBERT 版本");
    }
    if (stage == DatasetStage::Assemble) {
        const auto hubert_record = read_stage_record(root / "hubert");
        if (!options.staged_feature_version && hubert_record.if_contains("feature_version")) {
            input.feature_version = json_string(hubert_record, "feature_version");
        }
        if (!options.staged_f0_method && hubert_record.if_contains("f0_method")) {
            input.f0_method = json_string(hubert_record, "f0_method");
            input.if_f0 = input.f0_method != "none";
        }
        if (!std::filesystem::is_directory(root / "hubert") ||
            (input.if_f0 && !std::filesystem::is_directory(root / "pitch"))) {
            throw std::runtime_error("请先完成 extract-features 及所需的 extract-f0");
        }
        for (size_t index = 0; index < input.samples.size(); ++index) {
            check_dataset_stop(options.stop);
            require_stage_artifact(staged_segment(root / "hubert", index), "HuBERT 特征");
            if (input.if_f0) require_stage_artifact(staged_segment(root / "pitch", index), "F0 特征");
        }
        json::object dependencies{{"preprocessed", preprocessed_revision}};
        for (const auto* name : {"hubert", "pitch"}) {
            if (!input.if_f0 && std::string_view(name) == "pitch") continue;
            const auto record = read_stage_record(root / name);
            require_stage_revision(record, "preprocessed", preprocessed_revision,
                                   "预处理产物已更新，请重新提取 HuBERT 和所需的 F0 特征");
            if (std::string_view(name) == "hubert" && record.if_contains("feature_version") &&
                json_string(record, "feature_version") != input.feature_version) {
                throw std::runtime_error("HuBERT 版本已更改，请重新提取特征");
            }
            if (std::string_view(name) == "pitch" && record.if_contains("f0_method") &&
                json_string(record, "f0_method") != input.f0_method) {
                throw std::runtime_error("F0 方法已更改，请重新提取音高");
            }
            dependencies[name] = stage_revision(record);
        }
        auto config = options;
        config.sample_rate = input.sample_rate;
        config.version = input.feature_version;
        config.if_f0 = input.if_f0;
        config.f0_method = input.f0_method;
        config.highpass = input.highpass;
        config.normalize = input.normalize;
        config.official_slicer = input.official_slicer;
        config.official_per_seconds = input.official_per_seconds;
        config.official_overlap_seconds = input.official_overlap_seconds;
        config.official_tail_seconds = input.official_tail_seconds;
        return build_dataset_impl(config, {}, log, stage, &input, std::move(dependencies));
    }

    const bool pitch = stage == DatasetStage::Pitch;
    const bool normalize_hubert = !pitch && normalize_dataset_hubert_input(options);
    if (pitch && !input.if_f0) throw std::runtime_error("此数据集使用 --f0-method none，可跳过 extract-f0");
    DatasetStageDirectory output(root / (pitch ? "pitch" : "hubert"), options.overwrite);
    torch::NoGradGuard no_grad;
    struct Extractor {
        std::unique_ptr<rvc::models::HubertModel> hubert;
        std::unique_ptr<rvc::models::Rmvpe> rmvpe;
        std::shared_ptr<rvc::models::dml::DmlBackend> dml;
    };
    std::vector<Extractor> extractors;
    const auto load = [&](const DatasetOptions& config) {
        Extractor e;
        e.dml = load_dataset_directml(config, !pitch, pitch && input.f0_method == "rmvpe", log);
        if (!pitch && !e.dml) e.hubert = load_dataset_hubert(config);
        if (pitch && input.f0_method == "rmvpe") {
            if (config.rmvpe_weights.empty()) throw std::runtime_error("RMVPE 提取需要 --rvc-root");
            e.rmvpe = load_dataset_rmvpe(config);
        }
        extractors.push_back(std::move(e));
    };
    const auto& devices = pitch && !options.pitch_devices.empty() ? options.pitch_devices : options.feature_devices;
    if (devices.empty() || (pitch && input.f0_method == "pm")) {
        load(options);
    } else {
        const bool numeric_ids = devices.find_first_not_of("0123456789-") == std::string::npos;
        std::string_view list(devices);
        for (;;) {
            const auto comma = list.find(numeric_ids ? '-' : ',');
            auto id = std::string(list.substr(0, comma));
            if (id.empty()) throw std::invalid_argument("设备列表中有空的卡号");
            if (numeric_ids) id = "cuda:" + id;
            auto config = options;
            config.device = torch::kCPU;
            config.directml_adapter = -1;
            if (const auto adapter = rvc::models::dml::parse_adapter(id)) {
                config.directml_adapter = *adapter;
                id = std::format("dml:{}", *adapter);
            } else if (id == "cpu" || id == "cuda" || id.starts_with("cuda:")) {
                config.device = torch::Device(id == "cuda" ? "cuda:0" : id);
                id = config.device.str();
            } else {
                throw std::invalid_argument("feature_devices 中的设备无效：" + id);
            }
            emit_log(log, kLogInfo, std::format("[dataset] {} shard {}: {}", pitch ? "F0" : "HuBERT",
                                                extractors.size(), id));
            load(config);
            if (comma == list.npos) break;
            list.remove_prefix(comma + 1);
        }
    }

    // 并行策略（官方依据）：
    //   F0：pm 走 CPU 多进程（extract_f0.py:198-216 CPU 模式按 n_p 起进程）→ 可并行；
    //       rmvpe 在 CPU 设备上官方同样走 CPU 模式（webui.py:963-973：rmvpe 且没有 GPU 卡配置时
    //       调 extract_f0.py cpu n_p）；CUDA 按卡起进程（gpus_rmvpe），单卡 = 1 → 串行。
    //   HuBERT：官方按 GPU 数起进程（webui.py:1005-1037 extract_hubert_feature.py 的 n_part），
    //       单卡 = 1 → CUDA 串行；CPU 设备允许并行（C++ 便利超集，结果与串行逐位一致，测试覆盖）。
    const int process_count = resolve_process_count(options.n_process);
    const bool parallel_pitch =
        pitch && process_count > 1 && (input.f0_method == "pm" || options.device.is_cpu());
    const bool parallel_hubert = !pitch && process_count > 1 && options.device.is_cpu();
    const int threads = (devices.empty() || (pitch && input.f0_method == "pm")) && !extractors.front().dml &&
                        (parallel_pitch || parallel_hubert) ? process_count : 1;
    emit_log(log, kLogInfo,
             std::format("[dataset] {} 阶段：{} 线程（n_process={}，设备 {}）",
                         pitch ? "F0" : "HuBERT", threads, options.n_process,
                         options.device.str()));
    std::vector<std::string> errors(input.samples.size());
    const auto extract = [&](size_t index, const Extractor& e) {
        if (options.stop.stop_requested()) return;
        try {
            // torch::NoGradGuard 是线程局部的：每个工作线程都要自己建一个（否则会建 autograd 图）。
            torch::NoGradGuard no_grad;
            const auto tensors =
                dataset_value(load_feature_file(staged_segment(source / "feats", index)));
            const auto audio16 =
                dataset_value(resample_tensor(tensors.at("audio"), input.sample_rate, 16000));
            Tensor feature;
            if (pitch) {
                feature = torch::tensor(extract_dataset_f0(e.rmvpe.get(), e.dml.get(), audio16), torch::kFloat32);
            } else {
                feature = extract_dataset_hubert(e.hubert.get(), e.dml.get(), audio16,
                                                 input.feature_version == "v1", normalize_hubert);
            }
            auto saved = save_feature_file(staged_segment(output.work(), index),
                                           {{pitch ? "f0" : "hubert", feature}});
            if (!saved) {
                throw std::runtime_error(saved.error());
            }
        } catch (const std::exception& error) {
            errors[index] = error.what();
        }
    };
    std::map<std::tuple<std::string, int64_t, std::string, int64_t>, size_t> first_chunks;
    std::vector<size_t> unique_indices;
    std::vector<std::pair<size_t, size_t>> repeats;
    for (size_t i = 0; i < input.samples.size(); ++i) {
        const auto& entry = input.samples[i];
        if (entry.repeat > 1) {
            const auto key = std::make_tuple(entry.src, entry.speaker_id, entry.output_key, entry.chunk_index);
            if (entry.repeat_index == 0) first_chunks[key] = i;
            else if (const auto first = first_chunks.find(key); first != first_chunks.end()) {
                repeats.emplace_back(first->second, i);
                continue;
            }
        }
        unique_indices.push_back(i);
    }
    if (extractors.size() == 1) {
        parallel_for(unique_indices.size(), threads, [&](size_t i) { extract(unique_indices[i], extractors.front()); });
    } else {
        parallel_for(extractors.size(), static_cast<int>(extractors.size()), [&](size_t shard) {
            for (size_t i = shard; i < unique_indices.size() && !options.stop.stop_requested(); i += extractors.size())
                extract(unique_indices[i], extractors[shard]);
        });
    }
    for (size_t index = 0; index < errors.size(); ++index) {
        if (!errors[index].empty()) {
            throw std::runtime_error(std::format("{} 阶段第 {} 段失败：{}",
                                                 pitch ? "F0" : "HuBERT", index, errors[index]));
        }
    }
    for (const auto& [first, index] : repeats) {
        check_dataset_stop(options.stop);
        const auto from = staged_segment(output.work(), first);
        const auto to = staged_segment(output.work(), index);
        std::error_code error;
        std::filesystem::create_hard_link(from, to, error);
        if (error) std::filesystem::copy_file(from, to);
    }
    if (!repeats.empty()) emit_log(log, kLogInfo, std::format("[dataset] {} 提取 {} 段，复用 {} 条重复记录",
        pitch ? "F0" : "HuBERT", unique_indices.size(), repeats.size()));
    DatasetSummary summary;
    summary.segments = static_cast<int>(input.samples.size());
    for (const auto& entry : input.samples) {
        summary.seconds += entry.duration;
    }
    check_dataset_stop(options.stop);
    output.publish({{"preprocessed", preprocessed_revision},
                    {"feature_version", input.feature_version},
                    {"f0_method", input.if_f0 ? input.f0_method : "none"}});
    summary.manifest_path = to_utf8(source / "manifest.json");
    return summary;
} catch (const std::exception& error) {
    return std::unexpected(std::string{"数据集阶段失败："} + error.what());
}

std::expected<DatasetSummary, std::string> run_dataset_stage(
    const DatasetOptions& options, DatasetStage stage, const DatasetLog& log) try {
    const DatasetDirectoryLock lock(rvc::core::utf8_path(options.dataset_dir), true);
    return run_locked_dataset_stage(options, stage, log);
} catch (const std::exception& error) {
    return std::unexpected(std::string{"数据集阶段失败："} + error.what());
}

std::expected<Tensor, std::string> preprocess_audio(const DatasetOptions& options,
                                                    const std::string& wav_path) {
    auto samples = load_audio_at(wav_path, options.sample_rate);
    if (!samples) {
        return std::unexpected(samples.error());
    }
    return apply_rvc_preprocess(*samples, options.sample_rate, options.highpass,
                                options.normalize);
}

std::expected<Sample, std::string> load_sample(const std::string& manifest_path, size_t index) {
    try {
        const auto manifest_file = rvc::core::utf8_path(manifest_path);
        auto manifest = read_manifest(manifest_file);
        if (!manifest) {
            return std::unexpected(manifest.error());
        }
        if (index >= manifest->samples.size()) {
            return std::unexpected(
                std::format("load_sample: index {} 越界（manifest 共 {} 段）", index,
                            manifest->samples.size()));
        }

        // P0-3：spec 是对数 mel，必须与当前训练循环（trainer.cpp 的 y_hat_mel）用同一套参数。
        // 旧 manifest 没记 mel 节 = P0-3 前的 center=True/1e-5/128 bin 口径，不兼容，直接拒绝。
        const auto expected_mel =
            rvc::train::training_mel_params_for_sample_rate(manifest->sample_rate);
        if (!manifest->mel) {
            return std::unexpected(
                "旧数据集缺少 mel 参数（P0-3 前构建，spec 可能是 center=True/1e-5 旧口径），"
                "请用新版 build_dataset 重建数据集：" + manifest_path);
        }
        const MelManifest& mel = *manifest->mel;
        const bool mel_matches = mel.n_fft == expected_mel.n_fft &&
                                 mel.hop_length == expected_mel.hop_length &&
                                 mel.win_length == expected_mel.win_length &&
                                 mel.n_mels == expected_mel.n_mels &&
                                 mel.fmin == expected_mel.fmin && mel.fmax == expected_mel.fmax;
        if (!mel_matches) {
            return std::unexpected(std::format(
                "数据集 mel 参数与当前训练口径不一致（数据集 n_fft={} hop={} win={} n_mels={} "
                "fmin={} fmax={}；当前 n_fft={} hop={} win={} n_mels={} fmin={} fmax={}），请重建数据集：{}",
                mel.n_fft, mel.hop_length, mel.win_length, mel.n_mels, mel.fmin, mel.fmax,
                expected_mel.n_fft, expected_mel.hop_length, expected_mel.win_length,
                expected_mel.n_mels, expected_mel.fmin, expected_mel.fmax, manifest_path));
        }
        if (mel.center) {
            return std::unexpected(
                "数据集 mel 使用 center=true（P0-3 旧口径，帧数/相位与官方不同），请重建数据集：" +
                manifest_path);
        }
        const ManifestEntry& entry = manifest->samples[index];
        const auto feature_file = manifest_file.parent_path() / rvc::core::utf8_path(entry.feats);
        auto tensors = load_feature_file(feature_file);
        if (!tensors) {
            return std::unexpected(tensors.error());
        }
        const auto take = [&tensors](const std::string& name) -> Tensor {
            const auto found = tensors->find(name);
            if (found == tensors->end()) {
                throw std::runtime_error("特征文件缺少张量：" + name);
            }
            return found->second;
        };
        Sample sample;
        sample.hubert = take("hubert");
        sample.f0 = take("f0");
        sample.pitch = take("pitch");
        sample.pitchf = take("pitchf");
        sample.spec = take("spec");
        sample.rms = static_cast<float>(entry.rms);
        sample.speaker_id = entry.speaker_id;
        sample.training_repeat = entry.repeat_index > 0;

        const auto require = [](bool condition, const std::string& message) {
            if (!condition) {
                throw std::runtime_error(message);
            }
        };
        require(std::isfinite(sample.rms) && sample.rms >= 0.0F,
                "rms 必须是有限非负数（旧 manifest 缺字段时为 0）");
        require(sample.speaker_id >= 0,
                std::format("speaker_id 必须 >= 0（实际 {}）", sample.speaker_id));
        if (manifest->multispeaker) {
            require(!manifest->speakers.empty(), "多说话人 manifest 缺少 speakers 列表");
            const bool declared =
                std::any_of(manifest->speakers.begin(), manifest->speakers.end(),
                            [&sample](const SpeakerInfo& speaker) {
                                return speaker.id == sample.speaker_id;
                            });
            require(declared, std::format("样本 speaker_id={} 未在 manifest speakers 中声明",
                                          sample.speaker_id));
        }
        require(sample.hubert.dim() == 2, "hubert 必须是 2 维 [T50, C]");
        require(sample.hubert.size(1) == manifest->hubert_dim,
                std::format("hubert 维度 {} 与 manifest 的 hubert_dim {} 不一致",
                            sample.hubert.size(1), manifest->hubert_dim));
        require(sample.hubert.scalar_type() == torch::kFloat32, "hubert 必须是 float32");
        require(sample.spec.dim() == 2 && sample.spec.size(0) == expected_mel.n_mels,
                std::format("spec 必须是 [{}, T] float32（数据集 mel.n_mels={}）",
                            expected_mel.n_mels, mel.n_mels));
        require(sample.spec.scalar_type() == torch::kFloat32, "spec 必须是 float32");
        const int64_t t100 = sample.spec.size(1);
        require(sample.hubert.size(0) * 2 == t100,
                std::format("对齐失败：hubert {} 帧 ×2 != spec {} 帧", sample.hubert.size(0), t100));
        if (manifest->if_f0) {
            require(sample.f0.dim() == 1 && sample.f0.size(0) == t100, "f0 必须是 [T100]");
            require(sample.pitch.dim() == 1 && sample.pitch.size(0) == t100,
                    "pitch 必须是 [T100]");
            require(sample.pitchf.dim() == 1 && sample.pitchf.size(0) == t100,
                    "pitchf 必须是 [T100]");
            require(sample.f0.scalar_type() == torch::kFloat32, "f0 必须是 float32");
            require(sample.pitch.scalar_type() == torch::kInt64, "pitch 必须是 int64");
            require(sample.pitchf.scalar_type() == torch::kFloat32, "pitchf 必须是 float32");
            require(sample.pitch.min().item<int64_t>() >= 0 &&
                        sample.pitch.max().item<int64_t>() <= 255,
                    "pitch 必须在 [0, 255] 内");
        } else {
            require(sample.f0.numel() == 0 && sample.pitch.numel() == 0 &&
                        sample.pitchf.numel() == 0,
                    "if_f0=false 时 f0/pitch/pitchf 应为空张量");
        }

        // T-6b：48k 波形（GAN real 输入）。旧 manifest 没有 audio_shape → 兼容为空张量。
        if (!entry.audio_shape.empty()) {
            const auto found = tensors->find("audio");
            if (found == tensors->end()) {
                throw std::runtime_error("manifest 声明了 audio_shape 但特征文件缺少 'audio' 张量");
            }
            sample.audio = found->second;
            sample.has_audio = true;
            require(sample.audio.dim() == 1 && sample.audio.scalar_type() == torch::kFloat32,
                    "audio 必须是 1 维 float32 [N]");
            require(sample.audio.numel() == entry.audio_shape.front(),
                    std::format("audio 长度 {} 与 manifest audio_shape [{}] 不一致",
                                sample.audio.numel(), entry.audio_shape.front()));
            require(sample.audio.numel() ==
                        std::llround(entry.duration * static_cast<double>(manifest->sample_rate)),
                    std::format("audio 长度 {} 与 duration*sample_rate 不一致", sample.audio.numel()));
            require(tensor_is_finite(sample.audio), "audio 含 NaN/Inf");
        } else {
            sample.audio = torch::empty({0}, torch::TensorOptions().dtype(torch::kFloat32));
            sample.has_audio = false;
        }
        return sample;
    } catch (const std::exception& error) {
        return std::unexpected(std::string{"load_sample 失败："} + error.what());
    }
}

size_t sample_count(const std::string& manifest_path) {
    auto manifest = read_manifest(rvc::core::utf8_path(manifest_path));
    if (!manifest) {
        return 0;
    }
    return manifest->samples.size();
}


// ============================================================================
// 多说话人清单（官方 tools/multispeaker.py 的 C++ 等价实现）
// ============================================================================

namespace {

constexpr std::array<std::string_view, 10> kAudioExtensions{
    ".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus", ".aac", ".wma", ".mp4", ".mkv"};

std::string lower_ascii(std::string text) {
    for (char& value : text) {
        value = static_cast<char>(std::tolower(static_cast<unsigned char>(value)));
    }
    return text;
}

bool is_multispeaker_audio(const std::filesystem::path& path) {
    const auto extension = lower_ascii(to_utf8(path.extension()));
    return std::ranges::find(kAudioExtensions, std::string_view{extension}) != kAudioExtensions.end();
}

/// SHA-1 → 40 位小写十六进制（官方 multispeaker.py 用 hashlib.sha1(path).hexdigest()[:10]）。
std::string sha1_hex(std::string_view data) {
    std::uint32_t hash[5] = {0x67452301U, 0xEFCDAB89U, 0x98BADCFEU, 0x10325476U, 0xC3D2E1F0U};
    std::vector<std::uint8_t> message(data.begin(), data.end());
    const auto bit_length = static_cast<std::uint64_t>(message.size()) * 8U;
    message.push_back(0x80U);
    while (message.size() % 64U != 56U) {
        message.push_back(0U);
    }
    for (int shift = 7; shift >= 0; --shift) {
        message.push_back(static_cast<std::uint8_t>((bit_length >> (shift * 8)) & 0xFFU));
    }
    const auto rotate_left = [](std::uint32_t value, int count) {
        return (value << count) | (value >> (32 - count));
    };
    for (size_t chunk = 0; chunk < message.size(); chunk += 64U) {
        std::uint32_t words[80]{};
        for (int index = 0; index < 16; ++index) {
            const size_t base = chunk + static_cast<size_t>(index) * 4U;
            words[index] = (static_cast<std::uint32_t>(message[base]) << 24U) |
                           (static_cast<std::uint32_t>(message[base + 1]) << 16U) |
                           (static_cast<std::uint32_t>(message[base + 2]) << 8U) |
                           static_cast<std::uint32_t>(message[base + 3]);
        }
        for (int index = 16; index < 80; ++index) {
            words[index] = rotate_left(words[index - 3] ^ words[index - 8] ^
                                           words[index - 14] ^ words[index - 16],
                                       1);
        }
        std::uint32_t a = hash[0];
        std::uint32_t b = hash[1];
        std::uint32_t c = hash[2];
        std::uint32_t d = hash[3];
        std::uint32_t e = hash[4];
        for (int index = 0; index < 80; ++index) {
            std::uint32_t f = 0U;
            std::uint32_t k = 0U;
            if (index < 20) {
                f = (b & c) | ((~b) & d);
                k = 0x5A827999U;
            } else if (index < 40) {
                f = b ^ c ^ d;
                k = 0x6ED9EBA1U;
            } else if (index < 60) {
                f = (b & c) | (b & d) | (c & d);
                k = 0x8F1BBCDCU;
            } else {
                f = b ^ c ^ d;
                k = 0xCA62C1D6U;
            }
            const std::uint32_t temp = rotate_left(a, 5) + f + e + k + words[index];
            e = d;
            d = c;
            c = rotate_left(b, 30);
            b = a;
            a = temp;
        }
        hash[0] += a;
        hash[1] += b;
        hash[2] += c;
        hash[3] += d;
        hash[4] += e;
    }
    char buffer[41]{};
    std::snprintf(buffer, sizeof(buffer), "%08x%08x%08x%08x%08x", hash[0], hash[1], hash[2],
                  hash[3], hash[4]);
    return std::string{buffer};
}

/// 官方 os.path.normcase(os.path.abspath(path)) 的 Windows 等价（小写 + 反斜杠）。
std::string normalized_absolute_path(const std::filesystem::path& path) {
    std::error_code error;
    auto absolute = std::filesystem::absolute(path, error);
    if (error) {
        absolute = path;
    }
    absolute = absolute.lexically_normal();
    std::string text = to_utf8(absolute);
    for (char& value : text) {
        if (value == '/') {
            value = '\\';
        }
        value = static_cast<char>(std::tolower(static_cast<unsigned char>(value)));
    }
    return text;
}

bool parse_digits(std::string_view text, int64_t* value) {
    // 11 位以内足够表示 0~109 / 任意合理重复次数；超长直接判非法，避免溢出。
    if (text.empty() || text.size() > 11) {
        return false;
    }
    int64_t result = 0;
    for (const char character : text) {
        if (character < '0' || character > '9') {
            return false;
        }
        result = result * 10 + (character - '0');
    }
    *value = result;
    return true;
}

/// 官方 SPEAKER_DIR_RE = ^(.+)_(\d+)_(\d+)$ 的等价解析（从右侧切两个 '_'）。
bool parse_speaker_dir_name(const std::string& name, std::string* speaker_name, int64_t* speaker_id,
                            int64_t* repeat) {
    const auto last = name.rfind('_');
    if (last == std::string::npos || last == 0) {
        return false;
    }
    const auto previous = name.rfind('_', last - 1);
    if (previous == std::string::npos || previous == 0) {
        return false;
    }
    std::string parsed_name = name.substr(0, previous);
    int64_t parsed_id = 0;
    int64_t parsed_repeat = 0;
    if (!parse_digits(std::string_view{name}.substr(previous + 1, last - previous - 1),
                      &parsed_id) ||
        !parse_digits(std::string_view{name}.substr(last + 1), &parsed_repeat)) {
        return false;
    }
    if (parsed_name.empty() || parsed_id < 0 || parsed_id > 109 || parsed_repeat < 1) {
        return false;
    }
    *speaker_name = std::move(parsed_name);
    *speaker_id = parsed_id;
    *repeat = parsed_repeat;
    return true;
}

std::string make_output_key(size_t index, int64_t speaker_id, const std::filesystem::path& path) {
    const std::string digest = sha1_hex(normalized_absolute_path(path)).substr(0, 10);
    return std::format("ms{:04d}_s{:03d}_{}", index, speaker_id, digest);
}

std::vector<std::filesystem::path> list_direct_child_dirs(const std::filesystem::path& root) {
    std::vector<std::filesystem::path> children;
    std::error_code error;
    for (std::filesystem::directory_iterator iterator(
             root, std::filesystem::directory_options::skip_permission_denied, error);
         iterator != std::filesystem::directory_iterator(); iterator.increment(error)) {
        if (error) {
            break;
        }
        std::error_code entry_error;
        if (iterator->is_directory(entry_error) && !entry_error) {
            children.push_back(iterator->path());
        }
    }
    std::sort(children.begin(), children.end(), [](const auto& left, const auto& right) {
        return to_utf8(left.filename()) < to_utf8(right.filename());
    });
    return children;
}

std::vector<std::filesystem::path> list_audio_files_recursive(const std::filesystem::path& root,
                                                              std::stop_token stop = {}) {
    std::vector<std::filesystem::path> files;
    std::error_code error;
    for (std::filesystem::recursive_directory_iterator iterator(
             root, std::filesystem::directory_options::skip_permission_denied, error);
         iterator != std::filesystem::recursive_directory_iterator(); iterator.increment(error)) {
        if (error) {
            break;
        }
        if (stop.stop_requested()) return {};
        std::error_code entry_error;
        if (iterator->is_regular_file(entry_error) && !entry_error &&
            is_multispeaker_audio(iterator->path())) {
            files.push_back(iterator->path());
        }
    }
    std::sort(files.begin(), files.end(), [](const auto& left, const auto& right) {
        const auto left_parent = left.parent_path();
        const auto right_parent = right.parent_path();
        if (left_parent != right_parent) return left_parent < right_parent;
        return to_utf8(left.filename()) < to_utf8(right.filename());
    });
    return files;
}

std::string trimmed_row_field(const std::string& field) {
    constexpr auto whitespace = " \t\r\n\f\v";
    const auto first = field.find_first_not_of(whitespace);
    return first == std::string::npos ? std::string{} : field.substr(first, field.find_last_not_of(whitespace) - first + 1);
}

bool valid_speaker_name(std::string_view name) {
    return !name.empty() && name.find_first_of("|\r\n") == std::string_view::npos;
}

bool valid_output_key(std::string_view key) {
    return !key.empty() && key != "." && key != ".." &&
           key.find_first_of("/\\:*?\"<>|") == std::string_view::npos &&
           std::none_of(key.begin(), key.end(), [](unsigned char c) { return c < 0x20; });
}

}  // namespace

std::expected<MultispeakerRowResult, std::string> build_multispeaker_rows(
    const std::vector<MultispeakerRow>& rows, std::stop_token stop) {
    try {
        MultispeakerRowResult result;
        std::map<int64_t, std::string> names_by_id;
        for (size_t i = 0; i < rows.size(); ++i) {
            if (stop.stop_requested()) return std::unexpected("已取消扫描多说话人训练集");
            auto row = rows[i];
            row.path = trimmed_row_field(row.path);
            row.speaker_name = trimmed_row_field(row.speaker_name);
            if (row.path.empty() && row.speaker_name.empty() && row.speaker_id == -1 && row.repeat == 0) continue;
            const auto name = names_by_id.find(row.speaker_id);
            if (row.path.empty() || !valid_speaker_name(row.speaker_name) ||
                row.speaker_id < 0 || row.speaker_id >= kOfficialSpkEmbedDim || row.repeat < 1 ||
                (name != names_by_id.end() && name->second != row.speaker_name)) {
                result.invalid_rows.push_back(i + 1);
                continue;
            }
            std::error_code error;
            const auto folder = std::filesystem::absolute(rvc::core::utf8_path(row.path), error).lexically_normal();
            const auto files = error ? std::vector<std::filesystem::path>{} : list_audio_files_recursive(folder, stop);
            if (stop.stop_requested()) return std::unexpected("已取消扫描多说话人训练集");
            if (files.empty()) {
                result.invalid_rows.push_back(i + 1);
                continue;
            }
            row.path = to_utf8(folder);
            names_by_id.emplace(row.speaker_id, row.speaker_name);
            for (const auto& file : files) {
                result.manifest.entries.push_back({to_utf8(file), row.speaker_id, row.repeat,
                    make_output_key(result.manifest.entries.size(), row.speaker_id, file)});
            }
            result.manifest.rows.push_back(std::move(row));
        }
        for (const auto& [id, name] : names_by_id) result.manifest.speakers.push_back({id, name});
        return result;
    } catch (const std::exception& exception) {
        return std::unexpected(std::string{"扫描多说话人训练行失败："} + exception.what());
    }
}

std::expected<MultispeakerManifest, std::string> scan_multispeaker_root(const std::string& root) {
    try {
        if (root.empty()) {
            return std::unexpected("多说话人训练集总文件夹为空");
        }
        const auto root_path = rvc::core::utf8_path(root);
        std::error_code error;
        if (!std::filesystem::is_directory(root_path, error)) {
            return std::unexpected("多说话人训练集总文件夹不存在：" + root);
        }
        const auto child_dirs = list_direct_child_dirs(root_path);
        if (child_dirs.empty()) {
            return std::unexpected("多说话人训练集总文件夹中没有直接子文件夹");
        }
        MultispeakerManifest manifest;
        manifest.root = to_utf8(std::filesystem::absolute(root_path, error).lexically_normal());
        std::map<int64_t, std::string> names_by_id;
        std::vector<std::string> invalid;
        for (const auto& child : child_dirs) {
            const std::string child_name = to_utf8(child.filename());
            std::string speaker_name;
            int64_t speaker_id = 0;
            int64_t repeat = 0;
            const bool parsed =
                parse_speaker_dir_name(child_name, &speaker_name, &speaker_id, &repeat);
            const auto files = list_audio_files_recursive(child);
            const bool invalid_name = !parsed || !valid_speaker_name(speaker_name);
            const bool inconsistent = names_by_id.contains(speaker_id) &&
                                      names_by_id[speaker_id] != speaker_name;
            if (invalid_name || inconsistent || files.empty()) {
                invalid.push_back(child_name);
                continue;
            }
            names_by_id[speaker_id] = speaker_name;
            for (const auto& file : files) {
                MultispeakerEntry entry;
                entry.path = to_utf8(file);
                entry.speaker_id = speaker_id;
                entry.repeat = repeat;
                entry.output_key = make_output_key(manifest.entries.size(), speaker_id, file);
                manifest.entries.push_back(std::move(entry));
            }
        }
        if (!invalid.empty()) {
            std::string joined;
            for (size_t index = 0; index < invalid.size(); ++index) {
                if (index != 0) {
                    joined += ", ";
                }
                joined += invalid[index];
            }
            return std::unexpected(
                "多说话人子文件夹无效（格式应为 名称_ID_重复次数、ID 为 0~109、重复次数为正整数、"
                "同一 ID 的名称需一致且目录需有音频）：" +
                joined);
        }
        if (manifest.entries.empty()) {
            return std::unexpected("多说话人训练集总文件夹中没有有效音频");
        }
        for (const auto& [id, name] : names_by_id) {
            manifest.speakers.push_back(SpeakerInfo{id, name});
        }
        return manifest;
    } catch (const std::exception& exception) {
        return std::unexpected(std::string{"扫描多说话人训练集失败："} + exception.what());
    }
}

std::expected<void, std::string> write_multispeaker_manifest(const std::string& path,
                                                             const MultispeakerManifest& manifest) {
    std::filesystem::path temporary;
    try {
        if (manifest.entries.empty()) {
            return std::unexpected("multispeaker_manifest: entries 为空");
        }
        std::map<int64_t, std::string> names_by_id;
        for (const auto& speaker : manifest.speakers) {
            if (speaker.id < 0 || speaker.id > 109 || speaker.name.empty()) {
                return std::unexpected(std::format("multispeaker_manifest: speakers 非法（id={}）",
                                                   speaker.id));
            }
            if (!names_by_id.emplace(speaker.id, speaker.name).second) {
                return std::unexpected(std::format("multispeaker_manifest: speaker id 重复（{}）",
                                                   speaker.id));
            }
        }
        json::object root;
        root["version"] = json::value(1);
        root["source"] = json::value(manifest.rows.empty() ? "folder_scan" : "helper");
        root["root"] = json::value(manifest.root);
        if (!manifest.rows.empty()) {
            json::array rows;
            for (const auto& row : manifest.rows) {
                json::object item;
                item["path"] = row.path;
                item["speaker_name"] = row.speaker_name;
                item["speaker_id"] = row.speaker_id;
                item["repeat"] = row.repeat;
                rows.push_back(std::move(item));
            }
            root["rows"] = std::move(rows);
        }
        json::array speakers;
        for (const auto& speaker : manifest.speakers) {
            json::object item;
            item["id"] = json::value(speaker.id);
            item["name"] = json::value(speaker.name);
            speakers.push_back(json::value(std::move(item)));
        }
        root["speakers"] = json::value(std::move(speakers));
        json::array entries;
        for (const auto& entry : manifest.entries) {
            const auto found = names_by_id.find(entry.speaker_id);
            if (found == names_by_id.end()) {
                return std::unexpected(
                    std::format("multispeaker_manifest: entry 的 speaker_id={} 未声明",
                                entry.speaker_id));
            }
            if (entry.repeat < 1 || !valid_output_key(entry.output_key)) {
                return std::unexpected(std::format(
                    "multispeaker_manifest: entry 非法（path={}）", entry.path));
            }
            json::object item;
            item["path"] = json::value(entry.path);
            item["speaker_name"] = json::value(found->second);
            item["speaker_id"] = json::value(entry.speaker_id);
            item["repeat"] = json::value(entry.repeat);
            item["output_key"] = json::value(entry.output_key);
            entries.push_back(json::value(std::move(item)));
        }
        root["entries"] = json::value(std::move(entries));
        const auto path_value = rvc::core::utf8_path(path);
        if (!path_value.parent_path().empty()) {
            std::filesystem::create_directories(path_value.parent_path());
        }
        const std::string text = json::serialize(root);
        temporary = path_value;
        temporary += ".tmp." + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
        std::ofstream stream;
        stream.exceptions(std::ios::badbit | std::ios::failbit);
        stream.open(temporary, std::ios::binary | std::ios::trunc);
        stream.write(text.data(), static_cast<std::streamsize>(text.size()));
        stream.close();
        std::filesystem::rename(temporary, path_value);
        return {};
    } catch (const std::exception& exception) {
        if (!temporary.empty()) {
            std::error_code error;
            std::filesystem::remove(temporary, error);
        }
        return std::unexpected("写入 multispeaker_manifest 失败（" + path + "）：" + exception.what());
    }
}

std::expected<MultispeakerManifest, std::string> read_multispeaker_manifest(const std::string& path) {
    try {
        std::ifstream stream(rvc::core::utf8_path(path), std::ios::binary);
        if (!stream) {
            return std::unexpected("无法打开 multispeaker_manifest：" + path);
        }
        const std::string text((std::istreambuf_iterator<char>(stream)),
                               std::istreambuf_iterator<char>());
        const json::value root_value = json::parse(text);
        if (!root_value.is_object()) {
            return std::unexpected("multispeaker_manifest 根节点不是对象：" + path);
        }
        const json::object& root = root_value.as_object();
        if (json_int(root, "version") != 1) {
            return std::unexpected("不支持的 multispeaker_manifest 版本：" + path);
        }
        MultispeakerManifest manifest;
        if (const json::value* value = root.if_contains("root"); value != nullptr && value->is_string()) {
            manifest.root = std::string{value->as_string().c_str()};
        }
        if (const auto* rows = root.if_contains("rows")) {
            for (const auto& row : rows->as_array()) {
                const auto& item = row.as_object();
                manifest.rows.push_back({json_string(item, "path"), json_string(item, "speaker_name"),
                                         json_int(item, "speaker_id"), json_int(item, "repeat")});
            }
        }
        std::map<int64_t, std::string> names_by_id;
        std::unordered_map<std::string, bool> seen_keys;
        const auto& entries = require_field(root, "entries").as_array();
        for (const auto& item : entries) {
            if (!item.is_object()) {
                return std::unexpected("multispeaker_manifest entries 元素不是对象");
            }
            const json::object& object = item.as_object();
            MultispeakerEntry entry;
            entry.path = json_string(object, "path");
            const std::string speaker_name = json_string(object, "speaker_name");
            entry.speaker_id = json_int(object, "speaker_id");
            entry.repeat = json_int(object, "repeat");
            entry.output_key = json_string(object, "output_key");
            const bool inconsistent = names_by_id.contains(entry.speaker_id) &&
                                      names_by_id[entry.speaker_id] != speaker_name;
            if (!valid_speaker_name(speaker_name) || entry.speaker_id < 0 || entry.speaker_id >= kOfficialSpkEmbedDim ||
                entry.repeat < 1 || !valid_output_key(entry.output_key) || inconsistent) {
                return std::unexpected(
                    std::format("multispeaker_manifest 包含无效条目：{}", entry.path));
            }
            if (!seen_keys.emplace(entry.output_key, true).second) {
                return std::unexpected(
                    std::format("multispeaker_manifest 存在重复输出标识：{}", entry.output_key));
            }
            std::error_code error;
            if (!std::filesystem::is_regular_file(rvc::core::utf8_path(entry.path), error)) {
                return std::unexpected(
                    std::format("multispeaker_manifest 条目指向的文件不存在：{}", entry.path));
            }
            names_by_id[entry.speaker_id] = speaker_name;
            manifest.entries.push_back(std::move(entry));
        }
        if (manifest.entries.empty()) {
            return std::unexpected("multispeaker_manifest 没有有效条目：" + path);
        }
        for (const auto& [id, name] : names_by_id) {
            manifest.speakers.push_back(SpeakerInfo{id, name});
        }
        return manifest;
    } catch (const std::exception& exception) {
        return std::unexpected(std::string{"读取 multispeaker_manifest 失败（" + path + "）："} +
                               exception.what());
    }
}

std::expected<std::vector<int64_t>, std::string> load_sample_speakers(const std::string& manifest_path) {
    auto manifest = read_manifest(rvc::core::utf8_path(manifest_path));
    if (!manifest) {
        return std::unexpected(manifest.error());
    }
    std::vector<int64_t> speakers;
    speakers.reserve(manifest->samples.size());
    for (const auto& entry : manifest->samples) {
        speakers.push_back(entry.speaker_id);
    }
    return speakers;
}

std::expected<OfficialFilelist, std::string> load_training_mute_rows(const std::string& manifest_path) {
    const auto path = rvc::core::utf8_path(manifest_path);
    auto manifest = read_manifest(path);
    if (!manifest) return std::unexpected(manifest.error());
    if (!manifest->has_training_mute) return OfficialFilelist{};
    return read_official_filelist(to_utf8(path.parent_path() / "training_mute.txt"));
}

std::expected<std::vector<SpeakerInfo>, std::string> load_dataset_speakers(const std::string& manifest_path) {
    auto manifest = read_manifest(rvc::core::utf8_path(manifest_path));
    if (!manifest) return std::unexpected(manifest.error());
    return std::move(manifest->speakers);
}

std::vector<IndexFeatureGroup> group_index_features(
    const std::vector<torch::Tensor>& sample_features, const std::vector<int64_t>& sample_speaker_ids) {
    const bool multispeaker = std::ranges::any_of(sample_speaker_ids, [](int64_t id) { return id != 0; });
    return group_index_features(sample_features, sample_speaker_ids, multispeaker);
}

std::vector<IndexFeatureGroup> group_index_features(
    const std::vector<torch::Tensor>& sample_features,
    const std::vector<int64_t>& sample_speaker_ids, bool multispeaker) {
    if (sample_features.size() != sample_speaker_ids.size()) {
        throw std::runtime_error("index 分组：特征段数与 speaker_id 数量不一致");
    }
    if (sample_features.empty()) return {};
    if (!multispeaker) {
        // 单说话人：所有段拼成一个向量集（旧行为，文件名不带 _spkid）。
        return {IndexFeatureGroup{std::nullopt, torch::cat(sample_features, 0).contiguous()}};
    }
    std::map<int64_t, std::vector<torch::Tensor>> features_by_speaker;
    for (size_t index = 0; index < sample_features.size(); ++index) {
        features_by_speaker[sample_speaker_ids[index]].push_back(sample_features[index]);
    }
    std::vector<IndexFeatureGroup> groups;
    for (const auto& [speaker_id, features] : features_by_speaker) {
        groups.push_back(IndexFeatureGroup{speaker_id, torch::cat(features, 0).contiguous()});
    }
    return groups;
}

}  // namespace rvc::train
