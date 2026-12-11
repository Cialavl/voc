export module rvc.models;
import std;

export extern "C++" {

namespace rvc::models {
struct LegacyDemixOptions {
    int shifts = 0;
    bool split = true;
    double overlap = 0.25;
    bool operator==(const LegacyDemixOptions&) const = default;
};

inline double parse_demix_overlap(std::string_view text) {
    double value{};
    auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size() || !(value >= 0 && value < 1))
        throw std::invalid_argument("overlap 需要 [0, 1) 内的数值");
    return value;
}
}

// Praat 自相关（AC）基频提取的 C++ 移植（RVC 官方 pm 方法的等价实现）。
//
// 官方链路（RVC WebUI）：
//   infer/vc/pipeline.py::Pipeline.get_f0 的 pm 分支
//     f0 = parselmouth.Sound(x, 16000).to_pitch_ac(
//              time_step=0.01, voicing_threshold=0.6,
//              pitch_floor=50, pitch_ceiling=1100).selected_array["frequency"]
//   之后官方做「按 p_len 居中补零 / 截断」→ uv 插值 → 移调 → 255 桶粗量化
//   （这些后续步骤在 rvc::pipeline 里完成，本模块只负责 Praat AC 的逐帧 f0）。
//
// 移植依据：Praat 源码 fon/Sound_to_Pitch.cpp 的 Sound_into_PitchFrame +
// Sound_to_Pitch_any(AC_HANNING) 与 fon/Pitch.cpp 的 Pitch_pathFinder，
// 以及 melder/NUMinterpol.cpp 的 NUM_interpolate_sinc / NUMimproveExtremum、
// dwsys/NUM2.cpp 的 NUMminimize_brent。逐项常量：
//   periodsPerWindow = 3.0，window = 3/pitchFloor 秒的 Hann 窗（0.5-0.5cos）
//   dt_window = 3/50 = 0.06 s，nsamp_window = 958（@16 kHz，偶数化后）
//   nsampFFT = 2048（>= nsamp_window*(1+0.5) 的最小 2 的幂）
//   maximumLag = min(floor(nsamp_window/periodsPerWindow)+2, nsamp_window) = 321
//   maximumLag 内找局部极大 → 抛物线初估频率 → sinc(30) 估强度 → 至多 15 候选
//   → sinc(70) + Brent 精修（NUM_PEAK_INTERPOLATE_SINC70）
//   → 候选替换策略用 octaveCost=0.01（偏向高频，避免整周期倍频）
//   Pitch_pathFinder：Viterbi，octaveCost/octaveJumpCost=0.35/voicedUnvoicedCost=0.14，
//     清浊判决用 silenceThreshold=0.03、voicingThreshold=0.6 与帧相对强度。
//
// 帧率：1/time_step（官方 10 ms → 100 Hz 帧率）；帧数 =
//   floor((duration - dt_window)/time_step) + 1，首帧中心 =
//   duration/2 - 0.5*numberOfFrames*time_step + 0.5*time_step（Praat
//   Sampled_shortTermAnalysis 的对称布局）。
//
// 数值口径：与 Praat 一致地用 double 运算；ACF 用 FFT（自相关定理）计算，
// 再按 Praat 的做法除以窗自相关（windowR）做偏置修正；归一化因子在
// 「信号 ACF / 窗 ACF」的比值中抵消，因此 FFT 缩放约定不影响结果。
//
// 本文件不依赖 torch（便于测试）——输入是 16 kHz 单声道 float32 的 host 缓冲。

namespace rvc::models::pm {

/// Praat Sound_to_Pitch_ac 的参数（默认值 = 官方 pm 调用的实际取值）。
struct Options {
    /// 帧间隔（秒）。官方 pipeline.py: time_step = 160/16000 = 0.01。
    double time_step = 0.01;
    /// 最低基频（Hz）。官方 pipeline.py: f0_min = 50。
    double pitch_floor = 50.0;
    /// 最高基频（Hz）。官方 pipeline.py: f0_max = 1100。
    double pitch_ceiling = 1100.0;
    /// 清浊判决阈值。官方 pipeline.py 传 voicing_threshold=0.6（Praat 默认 0.45）。
    double voicing_threshold = 0.6;
    /// 每帧最多候选数（Praat 默认 15）。
    std::int64_t max_candidates = 15;
    /// 静音阈值（Praat 默认 0.03）。
    double silence_threshold = 0.03;
    /// 低音惩罚（Praat 默认 0.01）。
    double octave_cost = 0.01;
    /// 倍频跳变惩罚（Praat 默认 0.35）。
    double octave_jump_cost = 0.35;
    /// 清浊切换惩罚（Praat 默认 0.14）。
    double voiced_unvoiced_cost = 0.14;
    /// 分析窗包含的最低频周期数（Praat 默认 3.0）。
    double periods_per_window = 3.0;
};

/// 逐帧基频（Hz；0 = 清音），帧率 = 1/options.time_step。
///
/// audio: 16 kHz 单声道 float32，范围约 [-1, 1]（Praat Sound 的 xmin=0 布局）。
/// 返回长度 = floor((duration - dt_window)/time_step) + 1；
/// 输入短于一个分析窗（或 numberOfFrames < 1）时抛 std::runtime_error。
///
/// 与 Praat/parselmouth 的对应：等价于 Sound(x, 16000).to_pitch_ac(...) 的
/// selected_array["frequency"]（清音帧为 0）。padding/uv 插值/移调/粗量化由调用方
/// （rvc::pipeline::OfflinePipeline）按官方 pipeline.py 的先后顺序完成。
std::vector<float> pitch_ac(const std::vector<float>& audio, const Options& options = {});

/// 本次调用会得到的帧数（不实际做 FFT；参数非法时返回 0）。
std::int64_t frame_count(std::int64_t sample_count, int sample_rate, const Options& options = {});

}  // namespace rvc::models::pm

namespace rvc::models {
struct VrInferenceOptions {
    int window = 512;
    int aggression = 5;
    bool postprocess = false;
    float threshold = 0.2f;
    bool high_end = false;
    bool amp = true;
    bool fuse_conv_bn = false;
    bool channels_last = false;
    bool operator==(const VrInferenceOptions&) const = default;

    bool set(std::string_view key, std::string_view value, bool& tta) {
        const auto invalid = [&] { return std::invalid_argument("Invalid VR parameter " + std::string(key)); };
        const auto number = [&](auto& result) {
            auto [p, ec] = std::from_chars(value.data(), value.data() + value.size(), result);
            if (ec != std::errc{} || p != value.data() + value.size()) throw invalid();
        };
        if (key == "window_size") number(window);
        else if (key == "aggression") number(aggression);
        else if (key == "post_process_threshold") {
            number(threshold);
            if (!std::isfinite(threshold)) throw invalid();
        } else {
            bool* option = nullptr;
            if (key == "enable_tta") option = &tta;
            else if (key == "use_amp") option = &amp;
            else if (key == "high_end_process") option = &high_end;
            else if (key == "enable_post_process") option = &postprocess;
            else if (key == "fuse_conv_bn") option = &fuse_conv_bn;
            else if (key == "use_channels_last") option = &channels_last;
            else return false;
            if (value != "true" && value != "false") throw invalid();
            *option = value == "true";
        }
        return true;
    }
};
}

}
