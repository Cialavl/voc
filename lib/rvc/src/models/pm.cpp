#include "rvc/models/pm.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace rvc::models::pm {
namespace {

constexpr double kPi = 3.14159265358979323846264338327950288;
constexpr double kGoldenSection = 0.6180339887498949;  // Praat NUM_goldenSection
constexpr double kDoubleEpsilon = 2.220446049250313e-16;
constexpr double kAnalysisRate = 16000.0;  // Praat Sound 采样率（本移植只用于 16 kHz）

/// Praat Melder_ifloor：向下取整到 integer。
int64_t ifloor(double value) {
    return static_cast<int64_t>(std::floor(value));
}

bool is_voiced_frequency(double frequency, double ceiling) {
    // Praat: Pitch_util_frequencyIsVoiced(f, ceiling) = f > 0 && f < ceiling（NaN → false）。
    return frequency > 0.0 && frequency < ceiling;
}

// ===========================================================================
// FFT（radix-2，就地、2 的幂）
// ===========================================================================

class Fft {
 public:
    explicit Fft(int64_t size) : size_(size), rev_(size), cos_table_(size / 2), sin_table_(size / 2) {
        int64_t bits = 0;
        while ((int64_t{1} << bits) < size) {
            ++bits;
        }
        for (int64_t i = 0; i < size; ++i) {
            int64_t reversed = 0;
            for (int64_t bit = 0; bit < bits; ++bit) {
                reversed = (reversed << 1) | ((i >> bit) & 1);
            }
            rev_[i] = reversed;
        }
        for (int64_t i = 0; i < size / 2; ++i) {
            const double angle = -2.0 * kPi * static_cast<double>(i) / static_cast<double>(size);
            cos_table_[i] = std::cos(angle);
            sin_table_[i] = std::sin(angle);
        }
    }

    int64_t size() const { return size_; }

    /// 正向变换（e^{-i2πkn/N}），不归一化。
    void forward(std::vector<double>& re, std::vector<double>& im) const {
        for (int64_t i = 0; i < size_; ++i) {
            if (i < rev_[i]) {
                std::swap(re[i], re[rev_[i]]);
                std::swap(im[i], im[rev_[i]]);
            }
        }
        for (int64_t length = 2; length <= size_; length <<= 1) {
            const int64_t half = length / 2;
            const int64_t step = size_ / length;
            for (int64_t start = 0; start < size_; start += length) {
                for (int64_t j = 0; j < half; ++j) {
                    const double wr = cos_table_[j * step];
                    const double wi = sin_table_[j * step];
                    const int64_t a = start + j;
                    const int64_t b = a + half;
                    const double xr = re[b] * wr - im[b] * wi;
                    const double xi = re[b] * wi + im[b] * wr;
                    re[b] = re[a] - xr;
                    im[b] = im[a] - xi;
                    re[a] += xr;
                    im[a] += xi;
                }
            }
        }
    }

    /// 反向变换（e^{+i2πkn/N}），不归一化（两次正/反变换之间相差因子 N，
    /// 在本模块中会随「信号 ACF / 窗 ACF」的比值抵消）。
    void inverse(std::vector<double>& re, std::vector<double>& im) const {
        for (double& value : im) {
            value = -value;
        }
        forward(re, im);
        for (double& value : im) {
            value = -value;
        }
    }

 private:
    int64_t size_ = 0;
    std::vector<int64_t> rev_;
    std::vector<double> cos_table_;
    std::vector<double> sin_table_;
};

/// 用自相关定理（FFT → 功率谱 → IFFT）计算 ACF；返回 acf[0..max_lag]。
/// acf[l] = sum_j frame[j] * frame[j + l]（未归一化，尺度因子在各处比值中抵消）。
std::vector<double> autocorrelation(const Fft& fft, const std::vector<double>& frame, int64_t max_lag) {
    const int64_t size = fft.size();
    std::vector<double> re(static_cast<size_t>(size), 0.0);
    std::vector<double> im(static_cast<size_t>(size), 0.0);
    std::copy(frame.begin(), frame.end(), re.begin());
    fft.forward(re, im);
    for (int64_t i = 0; i < size; ++i) {
        re[static_cast<size_t>(i)] = re[static_cast<size_t>(i)] * re[static_cast<size_t>(i)] +
                                     im[static_cast<size_t>(i)] * im[static_cast<size_t>(i)];
        im[static_cast<size_t>(i)] = 0.0;
    }
    fft.inverse(re, im);
    std::vector<double> acf(static_cast<size_t>(max_lag + 1), 0.0);
    for (int64_t lag = 0; lag <= max_lag; ++lag) {
        acf[static_cast<size_t>(lag)] = re[static_cast<size_t>(lag)];
    }
    return acf;
}

// ===========================================================================
// NUMminimize_brent（Praat dwsys/NUM2.cpp:1763 的等价实现）
// ===========================================================================

template <typename Function>
double minimize_brent(Function function, double a, double b, double tolerance, double* best_value) {
    const double golden = 1.0 - kGoldenSection;
    const double sqrt_epsilon = std::sqrt(kDoubleEpsilon);
    constexpr int64_t kIterations = 60;

    double v = a + golden * (b - a);
    double fv = function(v);
    double x = v;
    double w = v;
    *best_value = fv;
    double fw = fv;
    for (int64_t iteration = 1; iteration <= kIterations; ++iteration) {
        const double middle_range = (a + b) / 2.0;
        const double tol_act = sqrt_epsilon * std::fabs(x) + tolerance / 3.0;
        const double range = b - a;
        if (std::fabs(x - middle_range) + range / 2.0 <= 2.0 * tol_act) {
            return x;
        }
        double new_step = golden * (x < middle_range ? b - x : a - x);
        if (std::fabs(x - w) >= tol_act) {
            const double t = (x - w) * (*best_value - fv);
            double q = (x - v) * (*best_value - fw);
            double p = (x - v) * q - (x - w) * t;
            q = 2.0 * (q - t);
            if (q > 0.0) {
                p = -p;
            } else {
                q = -q;
            }
            if (std::fabs(p) < std::fabs(new_step * q) && p > q * (a - x + 2.0 * tol_act) &&
                p < q * (b - x - 2.0 * tol_act)) {
                new_step = p / q;
            }
        }
        if (std::fabs(new_step) < tol_act) {
            new_step = new_step > 0.0 ? tol_act : -tol_act;
        }
        const double t = x + new_step;
        const double ft = function(t);
        if (ft <= *best_value) {
            if (t < x) {
                b = x;
            } else {
                a = x;
            }
            v = w;
            w = x;
            x = t;
            fv = fw;
            fw = *best_value;
            *best_value = ft;
        } else {
            if (t < x) {
                a = t;
            } else {
                b = t;
            }
            if (ft <= fw || w == x) {
                v = w;
                w = t;
                fv = fw;
                fw = ft;
            } else if (ft <= fv || v == x || v == w) {
                v = t;
                fv = ft;
            }
        }
    }
    return x;  // 达到迭代上限时返回当前最优（与 Praat 相同）
}

// ===========================================================================
// NUM_interpolate_sinc（Praat melder/NUMinterpol.cpp:31 的等价实现）
//
// y 的 0-based 下标 i 对应 Praat 的 1-based 下标 i+1。
// 插值点 x 使用 Praat 的 1-based 坐标（1 <= x <= y.size()）。
// ===========================================================================

double interpolate_sinc(const std::vector<double>& y, double x, int64_t max_depth) {
    const int64_t size = static_cast<int64_t>(y.size());
    if (size < 1) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const int64_t midleft = ifloor(x);
    const int64_t midright = midleft + 1;
    if (x < 1.0) {
        return y[0];  // 左侧常量外推
    }
    if (x > static_cast<double>(size)) {
        return y[static_cast<size_t>(size - 1)];  // 右侧常量外推
    }
    if (x == static_cast<double>(midleft)) {
        return y[static_cast<size_t>(midleft - 1)];  // 经过采样点
    }
    max_depth = std::min<int64_t>(max_depth, midright - 1);
    max_depth = std::min<int64_t>(max_depth, size - midleft);
    if (max_depth <= 0) {
        const int64_t nearest = static_cast<int64_t>(std::floor(x + 0.5));
        return y[static_cast<size_t>(std::clamp<int64_t>(nearest, 1, size) - 1)];
    }
    if (max_depth == 1) {
        const double yl = y[static_cast<size_t>(midleft - 1)];
        const double yr = y[static_cast<size_t>(midright - 1)];
        return yl + (x - static_cast<double>(midleft)) * (yr - yl);
    }
    if (max_depth == 2) {
        const double* raw = y.data();
        const double yl = raw[midleft - 1];
        const double yr = raw[midright - 1];
        const double dyl = 0.5 * (yr - raw[midleft - 2]);
        const double dyr = 0.5 * (raw[midright] - yl);
        const double fil = x - static_cast<double>(midleft);
        const double fir = static_cast<double>(midright) - x;
        return yl * fir + yr * fil -
               fil * fir * (0.5 * (dyr - dyl) + (fil - 0.5) * (dyl + dyr - 2.0 * (yr - yl)));
    }
    const int64_t left = midright - max_depth;
    const int64_t right = midleft + max_depth;
    // Praat 两半各自用升余弦窗，窗宽分母都是 (maxDepth + 0.5)：
    //   term(i) = 0.5 * sin(phi_i)/phi_i * (1 + cos(phi_i / (maxDepth + 0.5)))，phi_i = pi*(x-i)
    const double window_depth = static_cast<double>(max_depth) + 0.5;
    double result = 0.0;
    for (int64_t i = left; i <= midleft; ++i) {
        const double phase = kPi * (x - static_cast<double>(i));
        result += y[static_cast<size_t>(i - 1)] * 0.5 * std::sin(phase) / phase *
                  (1.0 + std::cos(phase / window_depth));
    }
    for (int64_t i = midright; i <= right; ++i) {
        const double phase = kPi * (x - static_cast<double>(i));
        result += y[static_cast<size_t>(i - 1)] * 0.5 * std::sin(phase) / phase *
                  (1.0 + std::cos(phase / window_depth));
    }
    return result;
}

// ===========================================================================
// NUMimproveMaximum（Praat melder/NUMinterpol.cpp:363 NUMimproveExtremum 的等价实现）
// interpolation_depth：0=NONE 1=PARABOLIC 2=CUBIC 3=SINC70 4=SINC700
// ixmid 为 Praat 1-based 下标；返回函数值（峰值高度），*ixmid_real 为改进后的 1-based 位置。
// ===========================================================================

double improve_maximum(const std::vector<double>& y, int64_t ixmid, int64_t interpolation_depth,
                       double* ixmid_real) {
    const int64_t size = static_cast<int64_t>(y.size());
    if (ixmid <= 1) {
        *ixmid_real = 1.0;
        return y[0];
    }
    if (ixmid >= size) {
        *ixmid_real = static_cast<double>(size);
        return y[static_cast<size_t>(size - 1)];
    }
    if (interpolation_depth <= 0) {
        *ixmid_real = static_cast<double>(ixmid);
        return y[static_cast<size_t>(ixmid - 1)];
    }
    if (interpolation_depth == 1) {
        const double dy = 0.5 * (y[static_cast<size_t>(ixmid)] - y[static_cast<size_t>(ixmid - 2)]);
        const double d2y = (y[static_cast<size_t>(ixmid - 1)] - y[static_cast<size_t>(ixmid - 2)]) +
                           (y[static_cast<size_t>(ixmid - 1)] - y[static_cast<size_t>(ixmid)]);
        *ixmid_real = static_cast<double>(ixmid) + dy / d2y;
        return y[static_cast<size_t>(ixmid - 1)] + 0.5 * dy * dy / d2y;
    }
    const int64_t depth = interpolation_depth == 2 ? 2 : (interpolation_depth == 3 ? 70 : 700);
    double minimum_value = 0.0;
    const double x = minimize_brent(
        [&y, depth](double value) { return -interpolate_sinc(y, value, depth); },
        static_cast<double>(ixmid) - 1.0, static_cast<double>(ixmid) + 1.0, 1e-10, &minimum_value);
    *ixmid_real = x;
    return -minimum_value;
}

// ===========================================================================
// Praat Sound_into_PitchFrame 的参数推导（Sound_to_Pitch_any 的公共部分）
// ===========================================================================

struct AnalysisGeometry {
    int64_t nsamp_period = 0;
    int64_t halfnsamp_period = 0;
    int64_t nsamp_window = 0;
    int64_t halfnsamp_window = 0;
    int64_t minimum_lag = 0;
    int64_t maximum_lag = 0;
    int64_t nsamp_fft = 0;
    int64_t brent_ixmax = 0;
    double dt = 0.0;         // 帧间隔
    double dt_window = 0.0;  // 分析窗时长
    int64_t number_of_frames = 0;
    double first_time = 0.0;
    double ceiling = 0.0;
};

AnalysisGeometry derive_geometry(int64_t sample_count, const Options& options) {
    if (sample_count <= 0) {
        throw std::runtime_error("pm: 输入音频为空");
    }
    if (options.time_step <= 0.0 || options.pitch_floor <= 0.0 || options.pitch_ceiling <= 0.0) {
        throw std::runtime_error("pm: time_step / pitch_floor / pitch_ceiling 必须为正");
    }
    if (options.pitch_floor >= options.pitch_ceiling) {
        throw std::runtime_error("pm: pitch_floor 必须小于 pitch_ceiling");
    }
    const double dx = 1.0 / kAnalysisRate;
    const double duration = static_cast<double>(sample_count) * dx;

    AnalysisGeometry geometry;
    geometry.dt = options.time_step;
    geometry.ceiling = std::min(options.pitch_ceiling, 0.5 / dx);  // Melder_clipRight(pitchCeiling, 0.5/dx)

    // 最长周期的采样数：用于局部均值（前后各一个周期）与局部峰值（前后各半周期）。
    geometry.nsamp_period = ifloor(1.0 / dx / options.pitch_floor);
    geometry.halfnsamp_period = geometry.nsamp_period / 2 + 1;

    // 分析窗：3 个最低频周期，偶数化。
    geometry.dt_window = options.periods_per_window / options.pitch_floor;
    int64_t nsamp_window = ifloor(geometry.dt_window / dx);
    geometry.halfnsamp_window = nsamp_window / 2 - 1;
    if (geometry.halfnsamp_window < 2) {
        throw std::runtime_error("pm: 分析窗过短（pitch_floor 太大或采样率太低）");
    }
    geometry.nsamp_window = geometry.halfnsamp_window * 2;

    // 滞后范围。
    geometry.minimum_lag =
        std::max<int64_t>(2, ifloor(1.0 / dx / geometry.ceiling));
    geometry.maximum_lag = std::min<int64_t>(
        ifloor(static_cast<double>(geometry.nsamp_window) / options.periods_per_window) + 2,
        geometry.nsamp_window);

    // 帧数 / 首帧时间（Praat Sampled_shortTermAnalysis，x1 = 0.5*dx）。
    if (geometry.dt_window > duration) {
        throw std::runtime_error("pm: 输入音频短于一个分析窗（需要 > " +
                                 std::to_string(geometry.dt_window) + " 秒）");
    }
    geometry.number_of_frames =
        ifloor((duration - geometry.dt_window) / geometry.dt) + 1;
    if (geometry.number_of_frames < 1) {
        throw std::runtime_error("pm: 分析得到 0 帧（音频过短）");
    }
    const double signal_mid = 0.5 * duration;  // x1 - 0.5*dx + 0.5*duration
    geometry.first_time = signal_mid - 0.5 * static_cast<double>(geometry.number_of_frames) *
                                            geometry.dt + 0.5 * geometry.dt;

    // FFT 长度：AC_HANNING 的 interpolation_depth = 0.5。
    constexpr double kInterpolationDepth = 0.5;
    int64_t nsamp_fft = 1;
    while (static_cast<double>(nsamp_fft) <
           static_cast<double>(geometry.nsamp_window) * (1.0 + kInterpolationDepth)) {
        nsamp_fft *= 2;
    }
    geometry.nsamp_fft = nsamp_fft;
    geometry.brent_ixmax = ifloor(static_cast<double>(geometry.nsamp_window) * kInterpolationDepth);
    return geometry;
}

// ===========================================================================
// 帧候选结构
// ===========================================================================

struct Candidate {
    double frequency = 0.0;
    double strength = 0.0;
};

struct PitchFrame {
    double intensity = 0.0;
    std::vector<Candidate> candidates;  // [0] = 当前最优（pathFinder 之后）；清音候选 frequency=0
};

/// Praat Sound_into_PitchFrame 的等价实现：算一帧的候选（未做 Viterbi）。
PitchFrame analyze_frame(const std::vector<double>& audio,
                         const std::vector<double>& window,
                         const std::vector<double>& window_r,
                         const Fft& fft,
                         const AnalysisGeometry& geometry,
                         const Options& options,
                         double global_peak,
                         double time) {
    const int64_t nx = static_cast<int64_t>(audio.size());
    const double dx = 1.0 / kAnalysisRate;
    const int64_t left_sample = ifloor((time - 0.5 * dx) / dx + 1.0);  // Sound x1 = 0.5*dx
    const int64_t right_sample = left_sample + 1;

    // ---- 局部均值（前后各一个最长周期）----
    int64_t start_sample = right_sample - geometry.nsamp_period;
    int64_t end_sample = left_sample + geometry.nsamp_period;
    // 稳健性：Praat 在调用方保证不越界（官方先补零），这里对过短输入做钳位。
    start_sample = std::max<int64_t>(1, start_sample);
    end_sample = std::min<int64_t>(nx, end_sample);
    double local_mean = 0.0;
    if (end_sample >= start_sample) {
        double sum = 0.0;
        for (int64_t i = start_sample; i <= end_sample; ++i) {
            sum += audio[static_cast<size_t>(i - 1)];
        }
        local_mean = sum / static_cast<double>(2 * geometry.nsamp_period);
    }

    // ---- 窗化帧（减掉局部均值后再加窗）----
    start_sample = right_sample - geometry.halfnsamp_window;
    end_sample = left_sample + geometry.halfnsamp_window;
    std::vector<double> frame(static_cast<size_t>(geometry.nsamp_window), 0.0);
    for (int64_t j = 1; j <= geometry.nsamp_window; ++j) {
        const int64_t sample = start_sample + (j - 1);
        if (sample < 1 || sample > nx) {
            frame[static_cast<size_t>(j - 1)] = 0.0;
            continue;
        }
        frame[static_cast<size_t>(j - 1)] =
            (audio[static_cast<size_t>(sample - 1)] - local_mean) * window[static_cast<size_t>(j - 1)];
    }

    // ---- 局部峰值（窗内、前后各半周期）→ 帧相对强度 ----
    int64_t peak_start = geometry.halfnsamp_window + 1 - geometry.halfnsamp_period;
    int64_t peak_end = geometry.halfnsamp_window + geometry.halfnsamp_period;
    if (peak_start < 1) {
        peak_start = 1;
    }
    if (peak_end > geometry.nsamp_window) {
        peak_end = geometry.nsamp_window;
    }
    double local_peak = 0.0;
    for (int64_t j = peak_start; j <= peak_end; ++j) {
        const double value = std::fabs(frame[static_cast<size_t>(j - 1)]);
        if (value > local_peak) {
            local_peak = value;
        }
    }
    PitchFrame pitch_frame;
    pitch_frame.intensity =
        (local_peak > global_peak ? 1.0 : (global_peak > 0.0 ? local_peak / global_peak : 0.0));

    // ---- 清音候选始终在 [0] ----
    pitch_frame.candidates.push_back(Candidate{});

    if (local_peak == 0.0) {
        return pitch_frame;
    }

    // ---- 自相关（FFT）→ 按窗自相关归一化 ----
    std::vector<double> acf = autocorrelation(fft, frame, geometry.brent_ixmax);
    const double acf_zero = acf[0];
    std::vector<double> r(static_cast<size_t>(geometry.brent_ixmax + 1), 0.0);
    r[0] = 1.0;
    if (acf_zero > 0.0) {
        for (int64_t i = 1; i <= geometry.brent_ixmax; ++i) {
            const double window_value = window_r[static_cast<size_t>(i)];
            r[static_cast<size_t>(i)] = (window_value > 0.0)
                                            ? acf[static_cast<size_t>(i)] / acf_zero / window_value
                                            : 0.0;
        }
    }
    // Praat 的 r 缓冲区支持负下标：rvec[0] 对应 lag = -brent_ixmax，rvec[brent_ixmax] = r[0]。
    // 用于 sinc 插值的 1-based VEC：下标 j ↔ lag = j - 1 - brent_ixmax。
    std::vector<double> rvec(static_cast<size_t>(2 * geometry.brent_ixmax + 1), 0.0);
    for (int64_t j = 1; j <= 2 * geometry.brent_ixmax + 1; ++j) {
        const int64_t lag = j - 1 - geometry.brent_ixmax;
        rvec[static_cast<size_t>(j - 1)] = r[static_cast<size_t>(lag < 0 ? -lag : lag)];
    }
    auto r_at = [&r](int64_t lag) { return r[static_cast<size_t>(lag)]; };

    const int64_t max_candidates =
        std::max<int64_t>(2, std::max<int64_t>(options.max_candidates,
                                               ifloor(geometry.ceiling / options.pitch_floor)));
    std::vector<int64_t> imax(static_cast<size_t>(max_candidates), 0);

    // ---- 第一遍：找局部极大，最多 max_candidates 个候选 ----
    for (int64_t i = 2; i < geometry.maximum_lag && i < geometry.brent_ixmax; ++i) {
        if (r_at(i) > 0.5 * options.voicing_threshold && r_at(i) > r_at(i - 1) &&
            r_at(i) >= r_at(i + 1)) {
            const double dr = 0.5 * (r_at(i + 1) - r_at(i - 1));
            const double d2r = (r_at(i) - r_at(i - 1)) + (r_at(i) - r_at(i + 1));
            if (!(d2r > 0.0) || !std::isfinite(d2r)) {
                continue;  // Praat 断言 d2r > 0；数值异常时跳过该峰
            }
            const double lag_estimate = static_cast<double>(i) + dr / d2r;
            const double frequency_of_maximum = 1.0 / dx / lag_estimate;
            if (!std::isfinite(frequency_of_maximum) || frequency_of_maximum <= 0.0) {
                continue;
            }
            // 用 sinc(30) 估强度：x 为 1-based rvec 坐标。
            double strength_of_maximum = interpolate_sinc(
                rvec, lag_estimate + static_cast<double>(geometry.brent_ixmax) + 1.0, 30);
            if (strength_of_maximum > 1.0) {
                strength_of_maximum = 1.0 / strength_of_maximum;
            }
            if (!std::isfinite(strength_of_maximum)) {
                continue;
            }
            int64_t place = 0;
            const int64_t current = static_cast<int64_t>(pitch_frame.candidates.size());
            if (current < max_candidates) {
                pitch_frame.candidates.push_back(Candidate{});
                place = current + 1;
            } else {
                double weakest = 2.0;
                for (int64_t iweak = 2; iweak <= max_candidates; ++iweak) {
                    const Candidate& candidate = pitch_frame.candidates[static_cast<size_t>(iweak - 1)];
                    if (candidate.frequency <= 0.0) {
                        continue;
                    }
                    const double local_strength =
                        candidate.strength -
                        options.octave_cost *
                            (std::log(options.pitch_floor / candidate.frequency) / std::log(2.0));
                    if (local_strength < weakest) {
                        weakest = local_strength;
                        place = iweak;
                    }
                }
                if (strength_of_maximum -
                        options.octave_cost *
                            (std::log(options.pitch_floor / frequency_of_maximum) / std::log(2.0)) <=
                    weakest) {
                    place = 0;
                }
            }
            if (place != 0) {
                pitch_frame.candidates[static_cast<size_t>(place - 1)].frequency = frequency_of_maximum;
                pitch_frame.candidates[static_cast<size_t>(place - 1)].strength = strength_of_maximum;
                imax[static_cast<size_t>(place - 1)] = i;
            }
        }
    }

    // ---- 第二遍：sinc(70) + Brent 精修频率与强度 ----
    for (int64_t i = 2; i <= static_cast<int64_t>(pitch_frame.candidates.size()); ++i) {
        if (imax[static_cast<size_t>(i - 1)] <= 0) {
            continue;
        }
        const int64_t vec_index = imax[static_cast<size_t>(i - 1)] + geometry.brent_ixmax + 1;
        double xmid = 0.0;
        const double ymid = improve_maximum(rvec, vec_index, /*SINC70=*/3, &xmid);
        const double lag_real = xmid - static_cast<double>(geometry.brent_ixmax) - 1.0;
        if (!(lag_real != 0.0) || !std::isfinite(lag_real)) {
            continue;
        }
        double strength = ymid;
        if (strength > 1.0) {
            strength = 1.0 / strength;
        }
        if (!std::isfinite(strength)) {
            continue;
        }
        pitch_frame.candidates[static_cast<size_t>(i - 1)].frequency = 1.0 / dx / lag_real;
        pitch_frame.candidates[static_cast<size_t>(i - 1)].strength = strength;
    }
    return pitch_frame;
}

/// Praat Pitch_pathFinder 的等价实现（Viterbi，pullFormants=false）。
void path_finder(std::vector<PitchFrame>& frames, const AnalysisGeometry& geometry,
                 const Options& options) {
    const int64_t frame_count_local = static_cast<int64_t>(frames.size());
    const double ceiling = geometry.ceiling;
    const double time_step_correction = 0.01 / geometry.dt;
    const double octave_jump_cost = options.octave_jump_cost * time_step_correction;
    const double voiced_unvoiced_cost = options.voiced_unvoiced_cost * time_step_correction;

    // delta[iframe][icand]；psi 记录上一帧的最优来源
    std::vector<std::vector<double>> delta(static_cast<size_t>(frame_count_local));
    std::vector<std::vector<int64_t>> psi(static_cast<size_t>(frame_count_local));
    for (int64_t iframe = 0; iframe < frame_count_local; ++iframe) {
        PitchFrame& frame = frames[static_cast<size_t>(iframe)];
        const double unvoiced_strength =
            options.voicing_threshold +
            std::max(0.0, options.silence_threshold <= 0.0
                              ? 0.0
                              : 2.0 - frame.intensity /
                                          (options.silence_threshold / (1.0 + options.voicing_threshold)));
        delta[static_cast<size_t>(iframe)].resize(frame.candidates.size(), 0.0);
        psi[static_cast<size_t>(iframe)].assign(frame.candidates.size(), 1);
        for (size_t icand = 0; icand < frame.candidates.size(); ++icand) {
            Candidate& candidate = frame.candidates[icand];
            const bool voiceless = !is_voiced_frequency(candidate.frequency, ceiling);
            delta[static_cast<size_t>(iframe)][icand] =
                voiceless
                    ? unvoiced_strength
                    : candidate.strength -
                          options.octave_cost *
                              (std::log(ceiling / candidate.frequency) / std::log(2.0));
        }
    }

    for (int64_t iframe = 1; iframe < frame_count_local; ++iframe) {
        const PitchFrame& prev_frame = frames[static_cast<size_t>(iframe - 1)];
        const PitchFrame& cur_frame = frames[static_cast<size_t>(iframe)];
        std::vector<double>& prev_delta = delta[static_cast<size_t>(iframe - 1)];
        std::vector<double>& cur_delta = delta[static_cast<size_t>(iframe)];
        std::vector<int64_t>& cur_psi = psi[static_cast<size_t>(iframe)];
        for (size_t icand2 = 0; icand2 < cur_frame.candidates.size(); ++icand2) {
            const double f2 = cur_frame.candidates[icand2].frequency;
            const bool current_voiceless = !is_voiced_frequency(f2, ceiling);
            double maximum = -1e30;
            int64_t place = 1;
            for (size_t icand1 = 0; icand1 < prev_frame.candidates.size(); ++icand1) {
                const double f1 = prev_frame.candidates[icand1].frequency;
                const bool previous_voiceless = !is_voiced_frequency(f1, ceiling);
                double transition_cost = 0.0;
                if (current_voiceless) {
                    transition_cost = previous_voiceless ? 0.0 : voiced_unvoiced_cost;
                } else if (previous_voiceless) {
                    transition_cost = voiced_unvoiced_cost;
                } else {
                    transition_cost = octave_jump_cost * std::fabs(std::log(f1 / f2) / std::log(2.0));
                }
                const double value = prev_delta[icand1] - transition_cost + cur_delta[icand2];
                if (value > maximum) {
                    maximum = value;
                    place = static_cast<int64_t>(icand1) + 1;
                }
            }
            cur_delta[icand2] = maximum;
            cur_psi[icand2] = place;
        }
    }

    // 回溯：最后一帧取 delta 最大者（严格大于，等价 Praat 的 tie-breaking）
    int64_t place = 1;
    double maximum = delta[static_cast<size_t>(frame_count_local - 1)][0];
    for (size_t icand = 1; icand < frames[static_cast<size_t>(frame_count_local - 1)].candidates.size();
         ++icand) {
        if (delta[static_cast<size_t>(frame_count_local - 1)][icand] > maximum) {
            maximum = delta[static_cast<size_t>(frame_count_local - 1)][icand];
            place = static_cast<int64_t>(icand) + 1;
        }
    }
    for (int64_t iframe = frame_count_local - 1; iframe >= 0; --iframe) {
        PitchFrame& frame = frames[static_cast<size_t>(iframe)];
        std::swap(frame.candidates[0], frame.candidates[static_cast<size_t>(place - 1)]);
        place = psi[static_cast<size_t>(iframe)][static_cast<size_t>(place - 1)];
    }
}

const std::vector<double>& cached_hanning_window(int64_t nsamp_window) {
    // 固定参数（16 kHz / floor=50）下窗口长度恒为 958，缓存一份即可。
    static std::vector<double> window;
    static int64_t cached_size = -1;
    if (cached_size != nsamp_window) {
        window.resize(static_cast<size_t>(nsamp_window));
        for (int64_t i = 1; i <= nsamp_window; ++i) {
            window[static_cast<size_t>(i - 1)] =
                0.5 - 0.5 * std::cos(2.0 * kPi * static_cast<double>(i) /
                                     static_cast<double>(nsamp_window + 1));
        }
        cached_size = nsamp_window;
    }
    return window;
}

}  // namespace

int64_t frame_count(int64_t sample_count, int sample_rate, const Options& options) {
    if (sample_count <= 0 || sample_rate <= 0 || options.time_step <= 0.0 ||
        options.pitch_floor <= 0.0) {
        return 0;
    }
    const double dx = 1.0 / static_cast<double>(sample_rate);
    const double duration = static_cast<double>(sample_count) * dx;
    const double dt_window = options.periods_per_window / options.pitch_floor;
    if (dt_window > duration) {
        return 0;
    }
    return ifloor((duration - dt_window) / options.time_step) + 1;
}

std::vector<float> pitch_ac(const std::vector<float>& audio, const Options& options) {
    if (audio.empty()) {
        throw std::runtime_error("pm: 输入音频为空");
    }
    if (std::abs(kAnalysisRate - 16000.0) > 1e-9) {
        throw std::runtime_error("pm: 只支持 16 kHz");
    }
    std::vector<double> signal(audio.begin(), audio.end());
    const int64_t nx = static_cast<int64_t>(signal.size());
    const AnalysisGeometry geometry = derive_geometry(nx, options);

    // ---- 全局峰值（相对强度阈值用）：先减全局均值，再取绝对值最大 ----
    double mean = 0.0;
    for (const double value : signal) {
        mean += value;
    }
    mean /= static_cast<double>(nx);
    double global_peak = 0.0;
    for (const double value : signal) {
        const double magnitude = std::fabs(value - mean);
        if (magnitude > global_peak) {
            global_peak = magnitude;
        }
    }
    std::vector<PitchFrame> frames(static_cast<size_t>(geometry.number_of_frames));
    if (global_peak == 0.0) {
        // 全静音：Praat 直接返回全清音的 Pitch。
        std::vector<float> result(static_cast<size_t>(geometry.number_of_frames), 0.0F);
        return result;
    }

    // ---- 窗 + 窗自相关（windowR：Praat 用 nsampFFT 做 FFT 后归一化到零滞后）----
    const std::vector<double>& window = cached_hanning_window(geometry.nsamp_window);
    const Fft fft(geometry.nsamp_fft);
    std::vector<double> window_r(static_cast<size_t>(geometry.brent_ixmax + 1), 0.0);
    {
        std::vector<double> window_acf = autocorrelation(fft, window, geometry.brent_ixmax);
        const double zero = window_acf[0];
        window_r[0] = 1.0;
        if (zero != 0.0) {
            for (int64_t i = 1; i <= geometry.brent_ixmax; ++i) {
                window_r[static_cast<size_t>(i)] = window_acf[static_cast<size_t>(i)] / zero;
            }
        }
    }

    // ---- 逐帧候选 ----
    for (int64_t iframe = 0; iframe < geometry.number_of_frames; ++iframe) {
        const double time = geometry.first_time + static_cast<double>(iframe) * geometry.dt;
        frames[static_cast<size_t>(iframe)] =
            analyze_frame(signal, window, window_r, fft, geometry, options, global_peak, time);
    }

    // ---- Viterbi 路径 ----
    path_finder(frames, geometry, options);

    std::vector<float> result(static_cast<size_t>(geometry.number_of_frames), 0.0F);
    for (int64_t iframe = 0; iframe < geometry.number_of_frames; ++iframe) {
        const PitchFrame& frame = frames[static_cast<size_t>(iframe)];
        const double frequency = frame.candidates.empty() ? 0.0 : frame.candidates[0].frequency;
        result[static_cast<size_t>(iframe)] =
            is_voiced_frequency(frequency, geometry.ceiling) ? static_cast<float>(frequency) : 0.0F;
    }
    return result;
}

}  // namespace rvc::models::pm
