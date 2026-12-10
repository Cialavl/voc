#include "lib/foundation/text/similarity.h"

#include "lib/foundation/text/text.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace voc::vocsp {
namespace {

std::vector<std::uint32_t> to_code_points(std::string_view text) {
    std::vector<std::uint32_t> out;
    out.reserve(text.size());
    for (std::size_t i = 0; i < text.size();) out.push_back(voc::utf8_next(text, i));
    return out;
}

// difflib.find_longest_match 的等价实现：命中长度相同时取起点更早的那块
struct Match {
    std::size_t a = 0;
    std::size_t b = 0;
    std::size_t size = 0;
};

Match longest_match(const std::vector<std::uint32_t>& a, std::size_t a_lo, std::size_t a_hi,
                    const std::vector<std::uint32_t>& b, std::size_t b_lo, std::size_t b_hi) {
    Match best;
    for (std::size_t i = a_lo; i < a_hi; ++i) {
        for (std::size_t j = b_lo; j < b_hi; ++j) {
            std::size_t k = 0;
            while (i + k < a_hi && j + k < b_hi && a[i + k] == b[j + k]) ++k;
            if (k > best.size) best = Match{i, j, k};
        }
    }
    return best;
}

} // namespace

double sequence_ratio(std::string_view a, std::string_view b) {
    const auto ca = to_code_points(a);
    const auto cb = to_code_points(b);
    const std::size_t total = ca.size() + cb.size();
    if (total == 0) return 1.0;

    // 递归式最长匹配块累加（显式栈，避免深递归）
    struct Range {
        std::size_t a_lo, a_hi, b_lo, b_hi;
    };
    std::vector<Range> stack{{0, ca.size(), 0, cb.size()}};
    std::size_t matched = 0;
    while (!stack.empty()) {
        const Range range = stack.back();
        stack.pop_back();
        if (range.a_lo >= range.a_hi || range.b_lo >= range.b_hi) continue;
        const Match m = longest_match(ca, range.a_lo, range.a_hi, cb, range.b_lo, range.b_hi);
        if (m.size == 0) continue;
        matched += m.size;
        stack.push_back({range.a_lo, m.a, range.b_lo, m.b});
        stack.push_back({m.a + m.size, range.a_hi, m.b + m.size, range.b_hi});
    }
    return 2.0 * static_cast<double>(matched) / static_cast<double>(total);
}

double coverage_ratio(std::string_view expected, std::string_view actual) {
    const auto a = to_code_points(expected);
    const auto b = to_code_points(actual);
    if (a.empty()) return 0.0;
    if (b.empty()) return 0.0;

    std::vector<int> prev(b.size() + 1, 0);
    std::vector<int> cur(b.size() + 1, 0);
    for (std::size_t i = 0; i < a.size(); ++i) {
        for (std::size_t j = 0; j < b.size(); ++j) {
            cur[j + 1] = (a[i] == b[j]) ? prev[j] + 1 : std::max(prev[j + 1], cur[j]);
        }
        std::swap(prev, cur);
        std::fill(cur.begin(), cur.end(), 0);
    }
    return static_cast<double>(prev[b.size()]) / static_cast<double>(a.size());
}

} // namespace voc::vocsp
