#include "detail/text_plan.h"

#include "detail/text_norm.h"
#include "detail/text_split.h"
#include "support/text.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace tvlib::detail::text {
namespace {

using u32 = std::uint32_t;

constexpr double kMinChunkSeconds = 1.0;   // 单段容量低于 1 秒说明参考音几乎占满上下文，没法生成

bool is_alnum(u32 cp) {
    return (cp >= '0' && cp <= '9') || (cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z');
}

u32 first_code_point(std::string_view s) {
    if (s.empty()) return 0;
    std::size_t i = 0;
    return next_code_point(s, i);
}

u32 last_code_point(std::string_view s) {
    if (s.empty()) return 0;
    std::size_t i = s.size() - 1;
    while (i > 0 && (static_cast<unsigned char>(s[i]) & 0xC0) == 0x80) --i;
    std::size_t tmp = i;
    return next_code_point(s, tmp);
}

// 拼接两个语义单元：中文标点后直接接，英文单词之间补空格，避免把两个词糊在一起。
std::string join_pieces(std::string_view a, std::string_view b) {
    if (a.empty()) return std::string(b);
    if (b.empty()) return std::string(a);
    if (a.back() == ' ' || b.front() == ' ') return std::string(a) + std::string(b);

    const u32 lc = last_code_point(a);
    const u32 fc = first_code_point(b);
    // 全角标点 / 中文收尾：直接接
    if (lc >= 0x3000 && lc <= 0xFFEF) return std::string(a) + std::string(b);
    if (lc < 0x80 && fc < 0x80) {
        const bool last_alnum = is_alnum(lc);
        const bool first_alnum = is_alnum(fc);
        // 英文单词之间、英文标点之后补一个空格；其余直接接
        if (last_alnum && first_alnum) return std::string(a) + " " + std::string(b);
        if (!last_alnum && first_alnum) return std::string(a) + " " + std::string(b);
        return std::string(a) + std::string(b);
    }
    // 中英混排：直接接（模型语料里中英之间不一定有空格）
    return std::string(a) + std::string(b);
}

// 按码点中位对半切开（用于 token 超限 / 极端兜底）
std::pair<std::string, std::string> split_half(std::string_view text) {
    std::vector<std::size_t> bounds;
    bounds.reserve(text.size());
    for (std::size_t i = 0; i < text.size();) {
        bounds.push_back(i);
        next_code_point(text, i);
    }
    bounds.push_back(text.size());
    const std::size_t count = bounds.size() - 1;
    if (count < 2) return {std::string(text), {}};

    const std::size_t mid = count / 2;
    return {std::string(text.substr(0, bounds[mid])), std::string(text.substr(bounds[mid]))};
}

// 把一段文本拆到满足 fits 为止（保序）；只有估价/分词器与规划假设不一致时的兜底路径。
void force_fit(std::string text, const std::function<bool(const std::string&)>& fits,
               std::vector<std::string>& out, int& splits) {
    if (text.empty()) return;
    if (fits(text) || text.size() <= 4) {
        out.push_back(std::move(text));
        return;
    }
    auto [head, tail] = split_half(text);
    if (head.empty() || tail.empty()) {
        out.push_back(std::move(text));
        return;
    }
    ++splits;
    force_fit(std::move(head), fits, out, splits);
    force_fit(std::move(tail), fits, out, splits);
}

} // namespace

TextPlan make_plan(const PlanLimits& limits, std::string_view gen_text, const TokenCounter& count_tokens) {
    if (!count_tokens) throw std::runtime_error("分段规划缺少 token 计数器");
    if (limits.max_text_tokens < 8) throw std::runtime_error("TL 太小，无法规划文本分段");

    const std::int64_t max_frames = limits.max_latent_frames - limits.prompt_frames;
    const double capacity_seconds = static_cast<double>(max_frames) * kFrameSeconds;
    if (max_frames < 1 || capacity_seconds * kCapacitySafety < kMinChunkSeconds)
        throw std::runtime_error("参考音过长：参考音占满上下文（Tp=" + std::to_string(limits.prompt_frames) +
                                 " 帧，LT=" + std::to_string(limits.max_latent_frames) + "），没有生成空间");

    TextPlan plan;
    plan.speed_ratio = std::clamp(limits.speed_ratio, 0.5, 2.0);
    plan.max_chunk_seconds = capacity_seconds * kCapacitySafety;

    // 1) 语义单元：整句优先，超长句按「子句 → 词 → 字符」降级。预算换算成「文本估价秒」时
    //    要除以语速系数（说得慢的参考音，同样容量能放的字更少）。
    const double text_budget = plan.max_chunk_seconds / plan.speed_ratio;
    const Segmentation seg = segment(gen_text, text_budget);
    plan.sentences = seg.sentences;
    plan.oversized_sentences = seg.oversized;
    plan.clause_splits = seg.clause_splits;
    plan.hard_splits = seg.hard_splits;
    if (seg.units.empty()) return plan;

    // 2) token 预算：单元本身先保证 token + EOS <= TL（超限就对半拆，保序）
    const auto fits_tokens = [&](std::string_view text) {
        return count_tokens(text) + 1 <= limits.max_text_tokens;
    };
    std::vector<std::string> units;
    units.reserve(seg.units.size());
    for (const auto& unit : seg.units) {
        if (fits_tokens(unit)) {
            units.push_back(unit);
            continue;
        }
        force_fit(unit, [&](const std::string& t) { return fits_tokens(t); }, units, plan.token_splits);
    }

    // 3) 装箱：按顺序贪心，每段都同时满足「时长容量（含生成余量）」与「token 预算」
    const auto chunk_fits = [&](const std::string& candidate) {
        if (!fits_tokens(candidate)) return false;
        const double spoken = approx_seconds(candidate, 1e9) * plan.speed_ratio;
        return fits_generation(spoken, max_frames);
    };

    std::string chunk;
    auto flush = [&] {
        if (chunk.empty()) return;
        PlannedChunk pc;
        pc.text = trim_copy(chunk);   // 换行句界会留下尾随空格，段落文本去掉首尾空白
        pc.seconds = approx_seconds(pc.text, 1e9) * plan.speed_ratio;
        pc.frames = planned_frames(pc.seconds, max_frames);   // 与采样器同一函数：估价 × 1.05 + 尾帧
        plan.total_seconds += pc.seconds;
        plan.chunks.push_back(std::move(pc));
        chunk.clear();
    };

    for (auto& unit : units) {
        // 单元自身先保证可装（正常情况下 segment 已经保证，这里只兜底）
        std::vector<std::string> pieces;
        force_fit(unit, chunk_fits, pieces, plan.hard_splits);
        for (auto& piece : pieces) {
            if (chunk.empty()) {
                chunk = std::move(piece);
                continue;
            }
            std::string candidate = join_pieces(chunk, piece);
            if (chunk_fits(candidate)) {
                chunk = std::move(candidate);
            } else {
                flush();
                chunk = std::move(piece);
            }
        }
    }
    flush();
    return plan;
}

} // namespace tvlib::detail::text
