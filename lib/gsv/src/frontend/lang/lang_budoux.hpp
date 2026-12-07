// ============================================================================
// src/frontend/lang/lang_budoux.hpp —— BudouX（budoux 0.10.4）Parser 的等价实现
//
// 依据：venv site-packages/budoux/parser.py:24-104（逐字符边界打分）+ 模型数据
//       out/models/frontend/lang.bin 的 {ja,zh}_feat/_off/_key/_score 段
//       （由 tools/py/export_frontend.py::_budoux_model_sections 导出）。
//
// Python 语义（必须逐位一致）：
//   base_score = -0.5 * sum(所有特征所有 score)
//   对 i in [1, len)：score = base_score
//       + UW1[s[i-3]] + UW2[s[i-2]] + UW3[s[i-1]] + UW4[s[i]] + UW5[s[i+1]] + UW6[s[i+2]]
//       + BW1[s[i-2:i]] + BW2[s[i-1:i+1]] + BW3[s[i:i+2]]
//       + TW1[s[i-3:i]] + TW2[s[i-2:i+1]] + TW3[s[i-1:i+2]] + TW4[s[i:i+3]]
//     （越界项与缺失键取 0；s 是码点序列，切片按码点）
//   score > 0 -> 在该位置断开（chunks.append(s[i])），否则并入当前 chunk。
// ============================================================================
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "frontend/data/gsvf.hpp"
#include "frontend/frontend_types.hpp"

namespace gsv::frontend::lang {

class BudouxModel {
public:
    // 从已打开的 lang.bin 中加载 prefix ∈ {"ja","zh"} 的模型；失败返回 Error{code="frontend_data"}。
    static std::optional<Error> load(const data::GsvfFile& file, std::string_view prefix, BudouxModel* out);

    // 对应 budoux.Parser.parse：按码点切分；空串返回空。
    std::vector<std::u32string> parse(std::u32string_view sentence) const;

    // 便于调试/单测：某特征（如 "UW1"）在 key 上的分值，缺失返回 0。
    std::int32_t feature_score(std::string_view feature_name, std::string_view key) const;
    double base_score() const noexcept { return base_score_; }
    bool loaded() const noexcept { return feature_count_ > 0; }

private:
    enum FeatureId : std::size_t {
        kBw1 = 0, kBw2, kBw3,
        kTw1, kTw2, kTw3, kTw4,
        kUw1, kUw2, kUw3, kUw4, kUw5, kUw6,
        kFeatureCount,
    };
    static constexpr std::array<std::string_view, kFeatureCount> kFeatureNames = {
        "BW1", "BW2", "BW3", "TW1", "TW2", "TW3", "TW4", "UW1", "UW2", "UW3", "UW4", "UW5", "UW6",
    };

    std::int32_t lookup(FeatureId id, std::u32string_view s, std::size_t begin, std::size_t end) const;

    std::array<std::unordered_map<std::string, std::int32_t>, kFeatureCount> scores_{};
    std::size_t feature_count_ = 0;
    double base_score_ = 0.0;
};

}  // namespace gsv::frontend::lang
