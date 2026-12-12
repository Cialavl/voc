#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
import std;
import voc.models.whisper.common.types;
import voc.workflows.workshop.slicing;

import voc.foundation.text;
import voc.foundation.similarity;
import voc.foundation.text_blocks;

namespace voc::vocsp {
namespace {

constexpr double kFrameSec = 0.01;    // 能量帧 10ms
constexpr double kVadWindowSec = 0.032;  // Silero 窗口 32ms

float clamp01(double v) { return static_cast<float>(std::clamp(v, 0.0, 1.0)); }

// 帧序列按采样位置取值的辅助（越界夹到端点）
int frame_index_of(double seconds, std::size_t count) {
    const auto index = static_cast<long long>(seconds / kFrameSec);
    return static_cast<int>(std::clamp<long long>(index, 0, static_cast<long long>(count) - 1));
}

struct IslandFeature {
    std::int64_t start = 0;   // 24kHz 采样
    std::int64_t end = 0;
    std::string asr_text;
    double duration = 0.0;    // 秒
    float energy_mean = 0.0f; // 0..1（按全局峰值归一）
    float vad_mean = 1.0f;    // 0..1
    float edge_start = 0.0f;  // 起点作为切点的质量 0..1
    float edge_end = 0.0f;    // 终点作为切点的质量 0..1
};

// 切点质量：越安静、越接近语音状态切换、前后静音越长 → 越好切
float edge_quality(double t, const std::vector<float>& energy, float peak,
                   const std::vector<float>* vad_probs) {
    if (energy.empty() || peak <= 1e-6f) return 0.0f;
    const int center = frame_index_of(t, energy.size());
    const int radius = 5;   // ±50ms

    float local_energy = 0.0f;
    int count = 0;
    for (int i = std::max(0, center - radius); i <= std::min(static_cast<int>(energy.size()) - 1, center + radius); ++i) {
        local_energy += energy[static_cast<std::size_t>(i)];
        ++count;
    }
    local_energy = count > 0 ? local_energy / static_cast<float>(count) / peak : 0.0f;

    float vad_here = 1.0f;
    float transition = 0.0f;
    if (vad_probs != nullptr && !vad_probs->empty()) {
        const auto vi = static_cast<std::size_t>(std::clamp<long long>(
            static_cast<long long>(t / kVadWindowSec), 0, static_cast<long long>(vad_probs->size()) - 1));
        vad_here = (*vad_probs)[vi];
        const auto before = static_cast<std::size_t>(std::clamp<long long>(static_cast<long long>(vi) - 3, 0,
                                                                          static_cast<long long>(vad_probs->size()) - 1));
        const auto after = std::min(vad_probs->size() - 1, vi + 3);
        transition = std::abs((*vad_probs)[after] - (*vad_probs)[before]);
    }

    return clamp01(0.45 * (1.0 - std::min(1.0f, local_energy)) + 0.35 * (1.0f - vad_here) + 0.20 * transition);
}

// 决策分档（align 与 rescore 共用，保证口径一致）
void finalize_quality(SegmentQuality& q, const AlignV5Options& options) {
    q.flags.clear();
    if (q.text < 0.45f) q.flags.emplace_back("text_mismatch");
    if (q.duration < 0.40f) q.flags.emplace_back("duration_outlier");
    if (q.boundary < 0.35f) q.flags.emplace_back("cut_in_speech");
    if (q.vad < 0.50f) q.flags.emplace_back("low_speech_ratio");

    if (q.alignment < options.review_threshold || q.text < options.reject_text)
        q.decision = Decision::Rejected;
    else if (q.alignment < options.accept_threshold || q.text < options.review_text || !q.flags.empty())
        q.decision = Decision::Review;
    else
        q.decision = Decision::Accepted;
}

// [start,end) 区间内的平均 VAD 概率；无 VAD 时返回 -1
float mean_vad_range(double start, double end, const std::vector<float>* vad_probs) {
    if (vad_probs == nullptr || vad_probs->empty()) return -1.0f;
    auto a = static_cast<long long>(std::floor(start / kVadWindowSec));
    auto b = static_cast<long long>(std::ceil(end / kVadWindowSec));
    a = std::clamp<long long>(a, 0, static_cast<long long>(vad_probs->size()) - 1);
    b = std::clamp<long long>(b, a, static_cast<long long>(vad_probs->size()) - 1);
    double sum = 0.0;
    for (auto i = a; i <= b; ++i) sum += (*vad_probs)[static_cast<std::size_t>(i)];
    return static_cast<float>(sum / static_cast<double>(b - a + 1));
}

// [start,end) 区间内的平均能量（按全局峰值归一）
float mean_energy_range(double start, double end, const std::vector<float>& frames, float peak) {
    if (frames.empty() || peak <= 1e-6f) return 0.0f;
    int a = frame_index_of(start, frames.size());
    int b = frame_index_of(end, frames.size());
    if (b < a) std::swap(a, b);
    double sum = 0.0;
    for (int i = a; i <= b; ++i) sum += frames[static_cast<std::size_t>(i)];
    return static_cast<float>(sum / static_cast<double>(b - a + 1) / peak);
}

} // namespace

AlignV5Result align_blocks_v5(const std::vector<std::string>& blocks, const whisper::AsrResult& asr,
                              const std::vector<SpeechIsland>& islands_in, const EnergyTrace& trace,
                              const std::vector<float>* vad_probs, const AlignV5Options& options,
                              const std::vector<std::string>* island_texts) {
    AlignV5Result result;
    if (blocks.empty() || islands_in.empty() || asr.tokens.empty()) return result;

    const double rate = static_cast<double>(options.sample_rate);

    // —— 语音岛特征 ——
    float peak = 0.0f;
    for (const float v : trace.frames) peak = std::max(peak, v);

    std::vector<IslandFeature> islands(islands_in.size());
    for (std::size_t k = 0; k < islands_in.size(); ++k) {
        auto& f = islands[k];
        f.start = static_cast<std::int64_t>(islands_in[k].start * rate);
        f.end = static_cast<std::int64_t>(islands_in[k].end * rate);
        f.duration = islands_in[k].duration();
        f.edge_start = edge_quality(islands_in[k].start, trace.frames, peak, vad_probs);
        f.edge_end = edge_quality(islands_in[k].end, trace.frames, peak, vad_probs);

        // 岛内平均能量 / VAD
        const int a = frame_index_of(islands_in[k].start, trace.frames.size());
        const int b = frame_index_of(islands_in[k].end, trace.frames.size());
        float sum = 0.0f;
        int n = 0;
        for (int i = a; i <= b; ++i) {
            sum += trace.frames[static_cast<std::size_t>(i)];
            ++n;
        }
        f.energy_mean = (n > 0 && peak > 1e-6f) ? (sum / static_cast<float>(n)) / peak : 0.0f;

        if (vad_probs != nullptr && !vad_probs->empty()) {
            const auto va = static_cast<std::size_t>(std::clamp<long long>(
                static_cast<long long>(islands_in[k].start / kVadWindowSec), 0,
                static_cast<long long>(vad_probs->size()) - 1));
            const auto vb = static_cast<std::size_t>(std::clamp<long long>(
                static_cast<long long>(islands_in[k].end / kVadWindowSec), 0,
                static_cast<long long>(vad_probs->size()) - 1));
            float acc = 0.0f;
            int cnt = 0;
            for (auto i = va; i <= vb; ++i) {
                acc += (*vad_probs)[i];
                ++cnt;
            }
            f.vad_mean = cnt > 0 ? acc / static_cast<float>(cnt) : 1.0f;
        } else {
            f.vad_mean = std::min(1.0f, f.energy_mean * 3.0f);   // 无 VAD 时用能量近似
        }
    }

    // 文本证据：优先用「逐岛独立转写」（准确得多）；
    // 没有的话退回「全档转写按 token 中点归岛」（会把邻句的字混进来）。
    if (island_texts != nullptr && island_texts->size() == islands.size()) {
        for (std::size_t k = 0; k < islands.size(); ++k)
            islands[k].asr_text = clean_for_match((*island_texts)[k]);
    }
    for (const auto& token : asr.tokens) {
        if (island_texts != nullptr && island_texts->size() == islands.size()) break;   // 逐岛文本已就绪
        const std::string cleaned = clean_for_match(token.text);
        if (cleaned.empty()) continue;
        const double mid = (token.start + token.end) * 0.5;
        for (std::size_t k = 0; k < islands_in.size(); ++k) {
            if (mid >= islands_in[k].start && mid < islands_in[k].end) {
                islands[k].asr_text += cleaned;
                break;
            }
        }
    }

    // —— 台词特征 ——
    std::vector<double> block_chars(blocks.size());
    double total_chars = 0.0;
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        block_chars[i] = static_cast<double>(std::max<std::int64_t>(1, count_chars(blocks[i])));
        total_chars += block_chars[i];
    }
    double total_speech = 0.0;
    for (const auto& island : islands) total_speech += island.duration;
    double cumulative_chars = 0.0;
    std::vector<double> expected_center(blocks.size());
    std::vector<double> expected_duration(blocks.size());
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        expected_duration[i] = block_chars[i] / total_chars * total_speech;
        expected_center[i] = (cumulative_chars + block_chars[i] * 0.5) / total_chars * total_speech;
        cumulative_chars += block_chars[i];
    }

    const auto n = static_cast<int>(blocks.size());
    const auto m = static_cast<int>(islands.size());
    const double inf = std::numeric_limits<double>::infinity();

    // dp[i][j]：前 i 条台词与 前 j 个语音岛 的最优代价
    std::vector<double> dp(static_cast<std::size_t>(n + 1) * static_cast<std::size_t>(m + 1), inf);
    std::vector<std::int8_t> action(static_cast<std::size_t>(n + 1) * static_cast<std::size_t>(m + 1), 0);
    // action: 1=match(1), 2..5=match(c 个岛), 6=miss, 7=extra
    auto at = [&](int i, int j) -> double& {
        return dp[static_cast<std::size_t>(i) * static_cast<std::size_t>(m + 1) + static_cast<std::size_t>(j)];
    };
    auto act = [&](int i, int j) -> std::int8_t& {
        return action[static_cast<std::size_t>(i) * static_cast<std::size_t>(m + 1) + static_cast<std::size_t>(j)];
    };
    at(0, 0) = 0.0;

    // 单条台词吃掉 [a, b) 这些岛的代价
    auto block_cost = [&](int block_index, int a, int b) -> double {
        if (b <= a) return inf;
        double duration = 0.0;
        std::string text;
        for (int k = a; k < b; ++k) {
            duration += islands[static_cast<std::size_t>(k)].duration;
            text += islands[static_cast<std::size_t>(k)].asr_text;
        }
        const std::string cleaned = clean_for_match(blocks[static_cast<std::size_t>(block_index)]);
        // 覆盖率口径：LCS(台词, 岛文本)/len(台词)，直接惩罚「漏字/被截断」，
        // 而 sequence_ratio 的分母会随实际文本长度自适应，导致「只对上前半句」也拿高分。
        const double text_coverage = (text.empty() || cleaned.empty()) ? 0.0 : coverage_ratio(cleaned, text);
        const double d_text = 1.0 - text_coverage;

        const double expected = std::max(expected_duration[static_cast<std::size_t>(block_index)], 0.25);
        const double d_duration = std::min(1.0, std::abs(duration - expected) / expected);

        const double edge_in = islands[static_cast<std::size_t>(a)].edge_start;
        const double edge_out = islands[static_cast<std::size_t>(b - 1)].edge_end;
        const double d_acoustic = 1.0 - 0.5 * (edge_in + edge_out);

        double vad = 0.0;
        for (int k = a; k < b; ++k) vad += islands[static_cast<std::size_t>(k)].vad_mean;
        vad /= static_cast<double>(b - a);
        const double d_vad = 1.0 - std::clamp(vad, 0.0, 1.0);

        const double center = (islands[static_cast<std::size_t>(a)].start / rate +
                               islands[static_cast<std::size_t>(b - 1)].end / rate) *
                              0.5;
        const double d_position =
            total_speech > 0.0 ? std::min(1.0, std::abs(center - expected_center[static_cast<std::size_t>(block_index)]) /
                                                   std::max(total_speech * 0.25, 0.5))
                               : 0.0;

        const double split_penalty = 0.10 * static_cast<double>(b - a - 1);
        return options.w_text * d_text + options.w_duration * d_duration + options.w_acoustic * d_acoustic +
               options.w_vad * d_vad + options.w_position * d_position + split_penalty;
    };

    for (int i = 1; i <= n; ++i) {
        for (int j = 0; j <= m; ++j) {
            // miss：第 i-1 条台词没有匹配
            if (j <= m && std::isfinite(at(i - 1, j))) {
                const double candidate = at(i - 1, j) + options.miss_penalty;
                if (candidate < at(i, j)) {
                    at(i, j) = candidate;
                    act(i, j) = 6;
                }
            }
            if (j == 0) continue;
            // extra：第 j-1 个岛没人要
            if (std::isfinite(at(i, j - 1))) {
                const double candidate = at(i, j - 1) + options.extra_penalty;
                if (candidate < at(i, j)) {
                    at(i, j) = candidate;
                    act(i, j) = 7;
                }
            }
            // match：第 i-1 条台词吃掉最后 c 个岛
            const int max_c = std::min(options.max_islands_per_block, j);
            for (int c = 1; c <= max_c; ++c) {
                const int prev = j - c;
                if (!std::isfinite(at(i - 1, prev))) continue;
                const double cost = at(i - 1, prev) + block_cost(i - 1, prev, j);
                if (cost < at(i, j)) {
                    at(i, j) = cost;
                    act(i, j) = static_cast<std::int8_t>(c);   // 1..5 表示 match 吃掉 c 个岛
                }
            }
        }
    }

    // 选总代价最小的终点（允许末尾有剩余岛）
    int best_j = 0;
    double best = inf;
    for (int j = 0; j <= m; ++j) {
        if (!std::isfinite(at(n, j))) continue;
        const double tail = options.extra_penalty * static_cast<double>(m - j);
        if (at(n, j) + tail < best) {
            best = at(n, j) + tail;
            best_j = j;
        }
    }
    if (!std::isfinite(best)) return result;

    // —— 回溯 ——
    struct Item {
        int block = -1;   // -1 表示 extra
        int a = 0;
        int b = 0;
        double cost = 0.0;
    };
    std::vector<Item> items;
    int i = n, j = best_j;
    while (i > 0) {
        const std::int8_t a = act(i, j);
        if (a == 6) {   // miss
            result.unmatched_blocks.push_back(i - 1);
            --i;
        } else if (a == 7) {   // extra
            ++result.extra_islands;
            --j;
        } else if (a >= 1 && a <= 5) {   // match
            const int c = a;
            const double cost = at(i, j) - at(i - 1, j - c);
            items.push_back({i - 1, j - c, j, cost});
            --i;
            j -= c;
        } else {
            break;
        }
    }
    std::reverse(items.begin(), items.end());

    // —— 组装输出与质量向量 ——
    double alignment_sum = 0.0;
    for (const auto& item : items) {
        AlignedSegmentV5 segment;
        segment.index = item.block;
        segment.start = islands[static_cast<std::size_t>(item.a)].start;
        segment.end = islands[static_cast<std::size_t>(item.b - 1)].end;
        segment.text = blocks[static_cast<std::size_t>(item.block)];
        segment.island_first = item.a;
        segment.island_last = item.b - 1;
        segment.cost = static_cast<float>(item.cost);

        std::string asr_text;
        double duration = 0.0;
        double vad = 0.0;
        for (int k = item.a; k < item.b; ++k) {
            asr_text += islands[static_cast<std::size_t>(k)].asr_text;
            duration += islands[static_cast<std::size_t>(k)].duration;
            vad += islands[static_cast<std::size_t>(k)].vad_mean;
        }
        vad /= static_cast<double>(item.b - item.a);

        const std::string cleaned = clean_for_match(segment.text);
        const double text_similarity = (asr_text.empty() || cleaned.empty()) ? 0.0 : sequence_ratio(cleaned, asr_text);
        const double expected = std::max(expected_duration[static_cast<std::size_t>(item.block)], 0.25);
        const double duration_fit = 1.0 - std::min(1.0, std::abs(duration - expected) / expected);
        const double edge_in = islands[static_cast<std::size_t>(item.a)].edge_start;
        const double edge_out = islands[static_cast<std::size_t>(item.b - 1)].edge_end;

        auto& q = segment.quality;
        q.text = clamp01(text_similarity);
        q.duration = clamp01(duration_fit);
        q.boundary = clamp01(0.5 * (edge_in + edge_out));
        q.vad = clamp01(vad);
        q.ctc_available = false;
        // 归一化后的匹配代价 → 对齐置信度
        const double max_cost = options.w_text + options.w_duration + options.w_acoustic + options.w_vad + options.w_position;
        q.alignment = clamp01(1.0 - item.cost / max_cost);

        // 决策把"文本对得上"当成硬条件：文本对不上的片段，时长再准也不该入库
        finalize_quality(q, options);

        alignment_sum += q.alignment;
        result.segments.push_back(std::move(segment));
    }
    if (!result.segments.empty()) result.mean_alignment = static_cast<float>(alignment_sum / result.segments.size());
    return result;
}

void rescore_alignment(AlignV5Result& result, const std::vector<std::string>& blocks,
                       const std::vector<SpeechIsland>& islands, const EnergyTrace& trace,
                       const std::vector<float>* vad_probs, const AlignV5Options& options) {
    if (result.segments.empty() || blocks.empty()) return;
    const double rate = static_cast<double>(options.sample_rate);

    float peak = 0.0f;
    for (const float v : trace.frames) peak = std::max(peak, v);

    std::vector<double> block_chars(blocks.size(), 0.0);
    double total_chars = 0.0;
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        block_chars[i] = static_cast<double>(std::max<std::int64_t>(1, count_chars(blocks[i])));
        total_chars += block_chars[i];
    }
    double total_speech = 0.0;
    for (const auto& island : islands) total_speech += island.duration();
    std::vector<double> expected_duration(blocks.size(), 0.0);
    std::vector<double> expected_center(blocks.size(), 0.0);
    double cumulative = 0.0;
    for (std::size_t i = 0; i < blocks.size() && total_chars > 0.0; ++i) {
        expected_duration[i] = block_chars[i] / total_chars * total_speech;
        expected_center[i] = (cumulative + block_chars[i] * 0.5) / total_chars * total_speech;
        cumulative += block_chars[i];
    }

    const double max_cost =
        options.w_text + options.w_duration + options.w_acoustic + options.w_vad + options.w_position;
    double alignment_sum = 0.0;

    for (auto& segment : result.segments) {
        if (segment.index < 0 || static_cast<std::size_t>(segment.index) >= blocks.size()) continue;
        const auto idx = static_cast<std::size_t>(segment.index);
        const double start = static_cast<double>(segment.start) / rate;
        const double end = static_cast<double>(segment.end) / rate;

        // 时长必须与 align 同口径：**语音岛时长之和**（纯语音时间），
        // 不能用段跨度——段跨度包含段内静音，会把 duration_fit 系统性压低。
        double speech = 0.0;
        for (const auto& island : islands) {
            const double a = std::max(start, island.start);
            const double b = std::min(end, island.end);
            if (b > a) speech += (b - a);
        }
        double duration = speech > 1e-3 ? speech : std::max(0.0, end - start);

        const double expected = std::max(expected_duration[idx], 0.25);
        // 已用独立无外扩音频核过全文的慢句，VAD 的延迟释放、呼吸和岛内停顿可能
        // 把短句时长显著拉长。仅在异常时按本句能量包络统计实际发声帧，保留原音区间。
        if (segment.quality.ctc_available && segment.quality.text >= .90f && segment.quality.vad >= .75f &&
            duration > expected * 1.6 && !trace.frames.empty()) {
            const auto first = trace.frames.begin() + frame_index_of(start, trace.frames.size());
            const auto last = trace.frames.begin() + frame_index_of(end, trace.frames.size()) + 1;
            if (first < last) {
                const float floor = std::max(.002f, *std::max_element(first, last) * .1f);
                double active = 0;
                for (auto frame = first; frame < last; ++frame) {
                    if (*frame <= floor) continue;
                    const auto vi = static_cast<std::size_t>((frame - trace.frames.begin()) * kFrameSec / kVadWindowSec);
                    active += vad_probs && vi < vad_probs->size() ? std::clamp((*vad_probs)[vi], 0.f, 1.f) : 1.f;
                }
                duration = std::min(duration, active * kFrameSec);
            }
        }
        const double duration_fit = 1.0 - std::min(1.0, std::fabs(duration - expected) / expected);
        const double edge_in = edge_quality(start, trace.frames, peak, vad_probs);
        const double edge_out = edge_quality(end, trace.frames, peak, vad_probs);

        // VAD 项保留 align 的岛内均值：它衡量「这段音频是不是语音」，与切点位置无关；
        // 若按段重算会混入两端的静音，系统性拉低分数。
        const double vad = std::clamp(static_cast<double>(segment.quality.vad), 0.0, 1.0);

        const double center = (start + end) * 0.5;
        const double d_position =
            total_speech > 0.0
                ? std::min(1.0, std::fabs(center - expected_center[idx]) / std::max(total_speech * 0.25, 0.5))
                : 0.0;
        const double split_penalty =
            0.10 * static_cast<double>(std::max(0, segment.island_last - segment.island_first));
        const double cost = options.w_text * (1.0 - static_cast<double>(segment.quality.text)) +
                            options.w_duration * (1.0 - duration_fit) +
                            options.w_acoustic * (1.0 - 0.5 * (edge_in + edge_out)) +
                            options.w_vad * (1.0 - vad) +
                            options.w_position * d_position + split_penalty;

        if (std::getenv("VOC_RESCORE_DEBUG") != nullptr && idx < 4) {
            std::fprintf(stderr, "[rescore] idx=%d start=%.2f end=%.2f dur=%.2f exp=%.2f fit=%.3f\n",
                         segment.index, start, end, duration, expected, duration_fit);
        }
        auto& q = segment.quality;
        q.duration = clamp01(duration_fit);
        q.boundary = clamp01(0.5 * (edge_in + edge_out));
        q.vad = clamp01(vad);
        if (max_cost > 1e-6) q.alignment = clamp01(1.0 - cost / max_cost);
        finalize_quality(q, options);
        alignment_sum += q.alignment;
    }
    result.mean_alignment = static_cast<float>(alignment_sum / static_cast<double>(result.segments.size()));
}

std::string describe_alignment(const AlignV5Result& result) {
    std::string out;
    out += std::format("segments={} unmatched={} extra_islands={} mean_alignment={:.3f}\n", result.segments.size(),
                       result.unmatched_blocks.size(), result.extra_islands, result.mean_alignment);
    out += "idx\tstart_s\tend_s\talign\ttext\tdur\tbnd\tvad\tdecision\tflags\ttranscript\n";
    for (const auto& s : result.segments) {
        std::string flags;
        for (const auto& f : s.quality.flags) {
            if (!flags.empty()) flags += ",";
            flags += f;
        }
        const char* decision = s.quality.decision == Decision::Accepted   ? "accepted"
                               : s.quality.decision == Decision::Review   ? "review"
                                                                         : "rejected";
        out += std::format("{}\t{:.2f}\t{:.2f}\t{:.2f}\t{:.2f}\t{:.2f}\t{:.2f}\t{:.2f}\t{}\t{}\t{}\n", s.index,
                           static_cast<double>(s.start) / 24000.0, static_cast<double>(s.end) / 24000.0,
                           s.quality.alignment, s.quality.text, s.quality.duration, s.quality.boundary, s.quality.vad,
                           decision, flags, s.text.substr(0, 30));
    }
    return out;
}

} // namespace voc::vocsp
