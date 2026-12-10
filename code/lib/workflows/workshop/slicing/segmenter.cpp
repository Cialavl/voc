#include "lib/workflows/workshop/slicing/segmenter.h"

#include "lib/foundation/text/text_blocks.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace voc::vocsp {
namespace {

struct Candidate {
    double time = 0.0;
    double energy = 0.0;
};

class Workspace {
public:
    Workspace(const std::vector<float>& mono, const EnergyTrace& trace, int sample_rate)
        : mono_(mono), trace_(trace), sample_rate_(sample_rate),
          total_duration_(sample_rate > 0 ? static_cast<double>(mono.size()) / sample_rate : 0.0) {}

    double total_duration() const { return total_duration_; }
    const EnergyTrace& trace() const { return trace_; }

    // 时间点附近是否安静（±150ms 的平均幅度低于全局的 70%）
    bool is_silence(double t, double factor = 0.7) const {
        const double s = std::max(0.0, t - 0.15);
        const double e = std::min(total_duration_, t + 0.15);
        if ((e - s) * sample_rate_ < 100.0) return false;
        return mean_abs_between(mono_, s, e, sample_rate_) < factor * trace_.mean_abs;
    }

    // target 附近、after 之后的静音候选点，按局部能量从低到高
    std::vector<Candidate> silence_candidates(double target, double radius, double after, int max_count) const {
        std::vector<Candidate> out;
        for (const double valley : trace_.valleys) {
            if (std::abs(valley - target) >= radius || valley <= after + 0.15) continue;
            const double s = std::max(0.0, valley - 0.1);
            const double e = std::min(total_duration_, valley + 0.1);
            const double energy = e > s ? mean_abs_between(mono_, s, e, sample_rate_)
                                        : std::numeric_limits<double>::infinity();
            out.push_back({valley, energy});
        }
        std::sort(out.begin(), out.end(), [](const Candidate& a, const Candidate& b) { return a.energy < b.energy; });
        if (static_cast<int>(out.size()) > max_count) out.resize(static_cast<std::size_t>(max_count));
        return out;
    }

    // 边界打分：有 ASR 用转写相似度；否则按「时长贴合 + 段落安静程度」
    double score(double start, double end, double expected, AsrVerifier* verifier, const std::string& text) const {
        const double duration = end - start;
        if (duration <= 0.15) return 0.0;
        if (verifier) return verifier->similarity(start, end, text);

        const double ratio = duration / std::max(expected, 1e-3);
        const double fit = std::exp(-std::abs(ratio - 1.0) * 1.5);
        const double local = mean_abs_between(mono_, start, end, sample_rate_);
        const double quiet = 1.0 - std::clamp(local / std::max(trace_.mean_abs, 1e-6), 0.0, 1.0);
        return fit * (0.55 + 0.45 * quiet);
    }

private:
    const std::vector<float>& mono_;
    const EnergyTrace& trace_;
    int sample_rate_;
    double total_duration_;
};

} // namespace

std::vector<Segment> segment_blocks(const std::vector<float>& mono, const std::vector<std::string>& blocks,
                                    const EnergyTrace& trace, const SegmentOptions& options) {
    std::vector<Segment> segments;
    if (blocks.empty() || mono.empty()) return segments;

    const Workspace workspace(mono, trace, options.sample_rate);
    const double total_duration = workspace.total_duration();

    std::vector<double> block_chars(blocks.size());
    double total_chars = 0.0;
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        block_chars[i] = static_cast<double>(std::max<std::int64_t>(1, count_chars(blocks[i])));
        total_chars += block_chars[i];
    }

    double previous_end = 0.0;
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        const double expected_chars = block_chars[i];
        const double expected_duration = expected_chars / total_chars * total_duration;
        const double expected_end = previous_end + expected_duration;

        auto candidates = workspace.silence_candidates(expected_end, std::max(1.5, expected_duration),
                                                       previous_end, 6);

        double best_end = expected_end;
        double best_score = workspace.score(previous_end, expected_end, expected_duration,
                                            options.verifier, blocks[i]);

        if (!candidates.empty()) {
            best_end = -1.0;
            best_score = 0.0;
            // 逐候选验证
            for (const auto& candidate : candidates) {
                double score = workspace.score(previous_end, candidate.time, expected_duration,
                                               options.verifier, blocks[i]);
                if (candidate.time - previous_end < expected_duration * 0.5) score *= 0.7;   // 惩罚过短
                if (score > best_score) {
                    best_score = score;
                    best_end = candidate.time;
                }
            }
            // 相似度过低时扩大搜索范围再试一轮
            if (best_score < 0.25) {
                const auto wider = workspace.silence_candidates(expected_end, std::max(3.0, expected_duration * 2.0),
                                                                previous_end, 12);
                for (const auto& candidate : wider) {
                    double score = workspace.score(previous_end, candidate.time, expected_duration,
                                                   options.verifier, blocks[i]);
                    if (candidate.time - previous_end < expected_duration * 0.5) score *= 0.7;
                    if (score > best_score) {
                        best_score = score;
                        best_end = candidate.time;
                    }
                }
            }
            if (best_end < 0.0) {
                best_end = expected_end;
                best_score = workspace.score(previous_end, best_end, expected_duration, options.verifier, blocks[i]);
            }
        }

        double end_time = std::min(best_end, total_duration);
        if (end_time <= previous_end) end_time = previous_end + 0.1;

        // 落点不在静音处时，吸附到 300ms 内最近的能量谷
        if (!workspace.is_silence(end_time) && best_score > 0.2) {
            for (const double valley : trace.valleys) {
                if (std::abs(valley - end_time) < 0.3 && valley > previous_end + 0.1) {
                    end_time = valley;
                    break;
                }
            }
        }

        end_time = std::min(end_time, total_duration);

        Segment segment;
        segment.index = static_cast<int>(i);
        segment.start = previous_end;
        segment.end = end_time;
        segment.text = blocks[i];
        segment.score = best_score;
        segments.push_back(std::move(segment));

        previous_end = end_time;
    }

    // 后处理：夹到有效区间，并补全最后一段的尾巴
    for (auto& segment : segments) {
        segment.start = std::clamp(segment.start, 0.0, total_duration);
        segment.end = std::clamp(segment.end, 0.0, total_duration);
    }
    if (!segments.empty() && segments.back().end < total_duration - 0.5) {
        segments.back().end = total_duration;
    }
    return segments;
}

std::vector<Segment> segments_from_islands(const std::vector<std::string>& blocks,
                                           const std::vector<SpeechIsland>& islands) {
    std::vector<Segment> segments;
    if (blocks.empty() || islands.empty()) return segments;

    std::vector<double> block_chars(blocks.size());
    double total_chars = 0.0;
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        block_chars[i] = static_cast<double>(std::max<std::int64_t>(1, count_chars(blocks[i])));
        total_chars += block_chars[i];
    }
    double total_speech = 0.0;
    for (const auto& island : islands) total_speech += island.duration();

    // 台词段按字数占比映射到"有声总时长"，边界取最近的岛边缘
    std::size_t island_index = 0;
    double consumed = 0.0;
    for (std::size_t b = 0; b < blocks.size(); ++b) {
        const double share = block_chars[b] / total_chars * total_speech;
        double accumulated = 0.0;
        const std::size_t first = island_index;
        while (island_index < islands.size()) {
            accumulated += islands[island_index].duration();
            ++island_index;
            if (accumulated >= share) break;
            if (island_index - first >= 4) break;   // 防止一段吃掉太多岛
        }
        const std::size_t last = island_index - 1;
        Segment segment;
        segment.index = static_cast<int>(b);
        segment.start = islands[first].start;
        segment.end = islands[last].end;
        segment.text = blocks[b];
        segment.score = 0.5;
        segments.push_back(std::move(segment));
        consumed += accumulated;
        if (island_index >= islands.size() && b + 1 < blocks.size()) break;
    }
    (void)consumed;
    return segments;
}

} // namespace voc::vocsp
