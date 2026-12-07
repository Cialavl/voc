// test_realtime_pm.cpp —— 实时 pm（Praat AC）f0 的验证。
//
// A. 逐块对拍：与官方 infer/rtrvc.py::RVC.get_f0(pm) 的参考比较（含 get_f0_post）。
//    参考由 code/lib/rvc/tools/ref/dump_realtime_pm_reference.py 生成
//    （默认 out/tmp/rvc_realtime_pm/refs，可用 RVC_RT_PM_REF_DIR 覆盖）：
//    <name>.in.f32（窗口 16 kHz float32）/ <name>.coarse.i64 / <name>.fine.f32 + index.json
//    → 校验 realtime_pm_f0 与官方的帧数、粗量化桶、fine Hz 逐项一致（参数：floor=65、
//      pad 370/371、p_len=len//160+1、uv 插值、移调、round）。
// B. 统计一致性：同一 16 kHz 语音上，流式 pm（逐块 window，两两重叠、按块补零）拼出的
//    f0 轮廓 vs 离线 pm（models::pm::pitch_ac，floor=50，整段）：
//    报告离线浊音帧中实时 pm 也判浊的比例、双方都浊帧上的中位半音差 / p95。
//    语音路径默认 out/tmp/rvc_pm_ref/refs/speech16k.wav，可用 RVC_RT_PM_SPEECH 覆盖；
//    缺失时整段 SKIP（只跑 A）。
//
// 运行（voc 或 RVC 仓库根目录均可；A 用相对路径 out/tmp/...）：
//   $env:RVC_RT_PM_REF_DIR = "<abs refs>"; out\bin\rvc_test_realtime_pm.exe

#include "rvc/core/audio.hpp"
#include "rvc/models/pm.hpp"
#include "rvc/pipeline/realtime.hpp"

#include "test_util.hpp"

#include <boost/json.hpp>
#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kSampleRate = 16000.0;
constexpr int64_t kBlockFrames16k = 1600;  // 100 ms @16 kHz（与实时引擎 block_frame_16k 一致）
constexpr int64_t kPmWindow = kBlockFrames16k + 800;  // rtrvc.py: f0_extractor_frame
constexpr double kRealtimeFirstFrameTime = 1.5 / 65.0;  // Praat Sampled_shortTermAnalysis t1

std::string read_text_file(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        throw std::runtime_error("cannot open " + path);
    }
    return std::string((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
}

std::vector<float> read_f32(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        throw std::runtime_error("cannot open " + path.string());
    }
    const std::streamsize bytes = stream.tellg();
    stream.seekg(0);
    std::vector<float> values(static_cast<std::size_t>(bytes / static_cast<std::streamsize>(sizeof(float))));
    if (!values.empty()) {
        stream.read(reinterpret_cast<char*>(values.data()), bytes);
    }
    return values;
}

std::vector<int64_t> read_i64(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        throw std::runtime_error("cannot open " + path.string());
    }
    const std::streamsize bytes = stream.tellg();
    stream.seekg(0);
    std::vector<int64_t> values(static_cast<std::size_t>(bytes / static_cast<std::streamsize>(sizeof(int64_t))));
    if (!values.empty()) {
        stream.read(reinterpret_cast<char*>(values.data()), bytes);
    }
    return values;
}

/// 把一段语音按实时引擎的方式切成窗口：第 b 块的窗口 = 流中最后 kPmWindow 个采样，
/// 起始部分（音流开始前）补零——与 RealtimeEngine 的 input_wav_res 零初始化一致。
std::vector<float> block_window(const std::vector<float>& speech, int64_t block) {
    const int64_t end = (block + 1) * kBlockFrames16k;
    const int64_t start = end - kPmWindow;
    std::vector<float> window(static_cast<std::size_t>(kPmWindow), 0.0F);
    const int64_t valid_start = std::max<int64_t>(0, start);
    if (valid_start < end && valid_start < static_cast<int64_t>(speech.size())) {
        const int64_t count = std::min<int64_t>(end, static_cast<int64_t>(speech.size())) - valid_start;
        const int64_t offset = window.size() - static_cast<std::size_t>(end - valid_start);
        std::copy(speech.begin() + valid_start, speech.begin() + valid_start + count,
                  window.begin() + static_cast<std::ptrdiff_t>(offset));
    }
    return window;
}

double percentile(std::vector<double> values, double fraction) {
    if (values.empty()) {
        return 0.0;
    }
    std::sort(values.begin(), values.end());
    const std::size_t index =
        static_cast<std::size_t>(std::min<double>(fraction, 1.0) * static_cast<double>(values.size() - 1));
    return values[index];
}

/// A. 与官方 rtrvc.py pm 参考逐块对拍。
void run_reference_checks(const std::filesystem::path& reference_dir, rvc::test::Report& report) {
    const auto index_path = reference_dir / "index.json";
    if (!std::filesystem::is_regular_file(index_path)) {
        std::printf("[SKIP] 参考目录不存在（%s）：只跑统计自检。\n", reference_dir.string().c_str());
        std::printf("       生成：python code/lib/rvc/tools/ref/dump_realtime_pm_reference.py --out %s\n",
                    reference_dir.string().c_str());
        return;
    }
    const auto root = boost::json::parse(read_text_file(index_path.string())).as_object();
    const auto& cases = root.at("cases").as_array();
    std::printf("[realtime-pm] 参考对拍：%s（%zu 个用例）\n", reference_dir.string().c_str(),
                cases.size());
    for (const auto& item : cases) {
        const auto& entry = item.as_object();
        const std::string name(entry.at("name").as_string());
        const double key_shift = entry.at("key_shift").as_double();
        const std::vector<float> input = read_f32(reference_dir / (name + ".in.f32"));
        const std::vector<int64_t> expected_coarse = read_i64(reference_dir / (name + ".coarse.i64"));
        const std::vector<float> expected_fine = read_f32(reference_dir / (name + ".fine.f32"));

        rvc::pipeline::RealtimeF0 actual;
        try {
            actual = rvc::pipeline::realtime_pm_f0(input, key_shift);
        } catch (const std::exception& error) {
            report.check_condition("realtime_pm/" + name + "/call", false);
            std::printf("        %s\n", error.what());
            continue;
        }
        report.check_condition("realtime_pm/" + name + "/frames",
                               actual.fine.size() == expected_fine.size());
        if (actual.fine.size() != expected_fine.size()) {
            std::printf("        actual=%zu expected=%zu\n", actual.fine.size(), expected_fine.size());
            continue;
        }
        const int64_t frames = static_cast<int64_t>(actual.fine.size());
        int64_t coarse_mismatch = 0;
        double max_abs_hz = 0.0;
        double max_rel = 0.0;
        for (int64_t i = 0; i < frames; ++i) {
            if (actual.coarse[static_cast<std::size_t>(i)] != expected_coarse[static_cast<std::size_t>(i)]) {
                ++coarse_mismatch;
            }
            const double diff = std::fabs(static_cast<double>(actual.fine[static_cast<std::size_t>(i)]) -
                                          static_cast<double>(expected_fine[static_cast<std::size_t>(i)]));
            max_abs_hz = std::max(max_abs_hz, diff);
            const double reference = std::fabs(static_cast<double>(expected_fine[static_cast<std::size_t>(i)]));
            if (reference > 1.0) {
                max_rel = std::max(max_rel, diff / reference);
            }
        }
        const bool coarse_ok = coarse_mismatch <= std::max<int64_t>(1, frames / 1000);
        report.check_condition("realtime_pm/" + name + "/coarse", coarse_ok);
        report.check_condition("realtime_pm/" + name + "/fine", max_rel <= 1e-4 && max_abs_hz <= 0.05);
        std::printf("        frames=%lld key_shift=%+.0f coarse_mismatch=%lld max_abs=%.6f Hz "
                    "max_rel=%.3e\n",
                    static_cast<long long>(frames), key_shift,
                    static_cast<long long>(coarse_mismatch), max_abs_hz, max_rel);
    }
}

/// B. 流式 pm 轮廓 vs 离线 pm（同一语音）。
void run_consistency_check(const std::filesystem::path& speech_path, rvc::test::Report& report) {
    if (!std::filesystem::is_regular_file(speech_path)) {
        std::printf("[SKIP] 统计一致性：找不到语音 %s\n", speech_path.string().c_str());
        return;
    }
    auto loaded = rvc::core::load_wav(speech_path);
    if (!loaded || loaded->sample_rate != static_cast<int>(kSampleRate)) {
        std::printf("[SKIP] 统计一致性：%s 不是 16 kHz WAV\n", speech_path.string().c_str());
        return;
    }
    const std::vector<float> speech = rvc::core::to_vector(loaded->samples);
    const int64_t blocks = static_cast<int64_t>(speech.size()) / kBlockFrames16k;

    // 流式：逐块 pm（key_shift=0），帧中心换算成绝对时间
    struct TimelineFrame {
        double time = 0.0;
        double hz = 0.0;
    };
    std::vector<TimelineFrame> timeline;
    for (int64_t block = 0; block < blocks; ++block) {
        const std::vector<float> window = block_window(speech, block);
        const rvc::pipeline::RealtimeF0 f0 = rvc::pipeline::realtime_pm_f0(window, 0.0);
        const int64_t window_start = (block + 1) * kBlockFrames16k - kPmWindow;
        for (std::size_t k = 0; k < f0.fine.size(); ++k) {
            const double center_sample =
                static_cast<double>(window_start) + (kRealtimeFirstFrameTime + 0.01 * static_cast<double>(k)) * kSampleRate;
            if (center_sample < 0.0) {
                continue;
            }
            TimelineFrame frame;
            frame.time = center_sample / kSampleRate;
            frame.hz = static_cast<double>(f0.fine[k]);
            timeline.push_back(frame);
        }
    }
    std::sort(timeline.begin(), timeline.end(),
              [](const TimelineFrame& a, const TimelineFrame& b) { return a.time < b.time; });

    // 离线：整段 pm（floor=50，模型/离线 pipeline 的默认参数）；帧中心 0.03 + 0.01*i
    rvc::models::pm::Options offline_options;
    const std::vector<float> offline = rvc::models::pm::pitch_ac(speech, offline_options);
    int64_t offline_voiced = 0;
    int64_t matched_voiced = 0;
    std::vector<double> semitones;
    for (std::size_t i = 0; i < offline.size(); ++i) {
        const double offline_hz = static_cast<double>(offline[i]);
        if (offline_hz <= 0.0) {
            continue;
        }
        ++offline_voiced;
        const double time = 0.03 + 0.01 * static_cast<double>(i);
        // 最近时间帧（实时帧距 10 ms；允许 ±6 ms 内匹配）
        auto it = std::lower_bound(timeline.begin(), timeline.end(), time,
                                   [](const TimelineFrame& frame, double value) { return frame.time < value; });
        const TimelineFrame* best = nullptr;
        double best_delta = 1e9;
        for (auto candidate = it; candidate != timeline.end() && candidate->time - time < 0.02; ++candidate) {
            const double delta = std::fabs(candidate->time - time);
            if (delta < best_delta) {
                best_delta = delta;
                best = &*candidate;
            }
        }
        if (it != timeline.begin()) {
            for (auto candidate = std::prev(it);; --candidate) {
                const double delta = std::fabs(candidate->time - time);
                if (delta < best_delta) {
                    best_delta = delta;
                    best = &*candidate;
                }
                if (candidate == timeline.begin() || time - candidate->time > 0.02) {
                    break;
                }
            }
        }
        if (best == nullptr || best_delta > 0.006 || best->hz <= 0.0) {
            continue;
        }
        ++matched_voiced;
        semitones.push_back(12.0 * std::log2(offline_hz / best->hz));
    }
    const double match_ratio =
        offline_voiced > 0 ? static_cast<double>(matched_voiced) / static_cast<double>(offline_voiced) : 0.0;
    std::vector<double> abs_semitones(semitones.size());
    for (std::size_t i = 0; i < semitones.size(); ++i) {
        abs_semitones[i] = std::fabs(semitones[i]);
    }
    const double median_abs = percentile(abs_semitones, 0.5);
    const double p95_abs = percentile(abs_semitones, 0.95);
    std::printf("[realtime-pm] 一致性：speech=%zu 采样 / %lld 块；离线浊音 %lld 帧，实时同判浊 "
                "%lld 帧（%.1f%%）；|半音差| median=%.4f p95=%.4f\n",
                speech.size(), static_cast<long long>(blocks),
                static_cast<long long>(offline_voiced), static_cast<long long>(matched_voiced),
                match_ratio * 100.0, median_abs, p95_abs);
    // 阈值说明：这是"实时 pm（floor 65、逐块 pad）vs 离线 pm（floor 50、整段）"的方法级差异，
    // 不是移植误差（移植误差由 A 组逐帧对拍保证：coarse 0 mismatch / fine ~1e-7）。
    // 同一语音的官方实现（Python 侧）统计为 voiced 97.6% / median 0.46 st / p95 1.82 st；
    // C++ 侧因帧时间映射与离线 uv 插值的细微口径差（本测试用最近帧匹配 ±6 ms），
    // 实测 0.54 / 2.22；阈值取官方值 + 合理余量。
    report.check_condition("realtime_pm/consistency/voiced_ratio", match_ratio >= 0.90);
    report.check_condition("realtime_pm/consistency/median_semitone", median_abs <= 0.65);
    report.check_condition("realtime_pm/consistency/p95_semitone", p95_abs <= 2.5);
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    rvc::test::Report report;
    std::printf("[realtime-pm] 实时 pm（Praat AC）f0 验证\n");

    std::filesystem::path reference_dir = "out/tmp/rvc_realtime_pm/refs";
    if (const char* env = std::getenv("RVC_RT_PM_REF_DIR"); env != nullptr && *env != '\0') {
        reference_dir = env;
    }
    run_reference_checks(reference_dir, report);

    std::filesystem::path speech_path = "out/tmp/rvc_pm_ref/refs/speech16k.wav";
    if (const char* env = std::getenv("RVC_RT_PM_SPEECH"); env != nullptr && *env != '\0') {
        speech_path = env;
    }
    run_consistency_check(speech_path, report);

    std::printf("[realtime-pm] failures=%d\n", report.failures());
    return report.exit_code();
}
