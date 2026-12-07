#pragma once
// 长文本切分（纯文本，不依赖 torch / sentencepiece）。
//
// 目标：给「单次生成只能容纳固定时长」的模型准备分段文本——
//   * 优先整句；句子装不下才在子句标点处拆；再不行才按空白词、最后按字符平衡硬切；
//   * 任何情况下都不丢字、不重排、不把一个词从中间劈开（字符硬切是最后手段）；
//   * 返回的每个单元都是完整语义片段，调用方（text_plan）负责把它们装箱到容量上限。
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace tvlib::detail::text {

// 切分统计：供上层日志说明「为什么拆了句子」
struct Segmentation {
    std::vector<std::string> units;   // 按原文顺序的语义单元（已去掉首尾空白）
    int sentences     = 0;            // 原句数
    int oversized     = 0;            // 超过时长上限、触发降级的句数
    int clause_splits = 0;            // 在子句标点处拆开的次数
    int hard_splits   = 0;            // 无标点可依、按字符硬切的次数
};

// 句末标点处切句：。！？；! ? ; ~ … 与换行；句末收尾引号/括号跟随前句。
std::vector<std::string> split_sentences(std::string_view text);

// 子句标点处切分：，、：, : —— 等（用于超长句降级）。
std::vector<std::string> split_clauses(std::string_view text);

// 切成语义单元：
//   * max_seconds <= 0 时只按句切，不做长度约束；
//   * 否则保证 approx_seconds(unit) <= max_seconds（可能把超长句拆成多个单元）。
Segmentation segment(std::string_view text, double max_seconds);

} // namespace tvlib::detail::text
