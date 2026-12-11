module voc.audio.analysis.speech_islands;
import std;

extern "C++" {
namespace voc::audio {
std::vector<SpeechIsland> islands_from_probs(const std::vector<float>& probs, const VadOptions& options, double window_seconds) {
    std::vector<SpeechIsland> raw;
    if (probs.empty()) return raw;

    bool in_speech = false;
    double start = 0.0;
    for (std::size_t i = 0; i < probs.size(); ++i) {
        const double t = static_cast<double>(i + 1) * window_seconds;
        if (!in_speech && probs[i] >= options.threshold_on) {
            in_speech = true;
            start = static_cast<double>(i) * window_seconds;
        } else if (in_speech && probs[i] < options.threshold_off) {
            in_speech = false;
            raw.push_back({start, t});
        }
    }
    if (in_speech) raw.push_back({start, static_cast<double>(probs.size()) * window_seconds});

    // 合并短间隔
    std::vector<SpeechIsland> merged;
    for (const auto& island : raw) {
        if (!merged.empty() && island.start - merged.back().end <= options.min_gap) {
            merged.back().end = island.end;
        } else {
            merged.push_back(island);
        }
    }

    std::vector<SpeechIsland> out;
    for (auto island : merged) {
        if (island.duration() < options.min_speech) continue;
        island.start = std::max(0.0, island.start - options.padding);
        island.end += options.padding;
        out.push_back(island);
    }
    return out;
}

std::vector<SpeechIsland> islands_from_energy(const std::vector<float>& frames, const VadOptions& options) {
    std::vector<SpeechIsland> out;
    if (frames.empty()) return out;

    float peak = 0.0f;
    for (const float v : frames) peak = std::max(peak, v);
    if (peak <= 1e-9f) return out;
    const float threshold = peak * 0.05f;

    constexpr double kFrame = 0.01;
    const int merge_gap = static_cast<int>(options.min_gap / kFrame);
    int run_start = -1;
    int run_end = -1;
    int silent = 0;
    auto flush = [&] {
        if (run_start < 0) return;
        const double start = static_cast<double>(run_start) * kFrame;
        const double end = (static_cast<double>(run_end) + 1.0) * kFrame;
        if (end - start >= options.min_speech) out.push_back({start, end});
    };

    for (int i = 0; i < static_cast<int>(frames.size()); ++i) {
        if (frames[static_cast<std::size_t>(i)] >= threshold) {
            if (run_start < 0) run_start = i;
            run_end = i;
            silent = 0;
        } else if (run_start >= 0) {
            if (++silent >= std::max(1, merge_gap)) {
                flush();
                run_start = run_end = -1;
                silent = 0;
            }
        }
    }
    flush();
    return out;
}

}
}
