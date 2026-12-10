// ============================================================================
// src/frontend/pre_seg.hpp —— 文本切分（pre_seg_text 与 cut0..cut5）
//
// 严格复刻仓库：
//   GPT_SoVITS/TTS_infer_pack/TextPreprocessor.py:28-49(get_first/merge_short), 77-115(pre_seg_text), 224-239(filter_text/replace_consecutive_punctuation)
//   GPT_SoVITS/TTS_infer_pack/text_segmentation_method.py:4-184(cut0..cut5/split/split_big_text)
// Python 侧全部按码点计数；本实现统一走 gsv::utf8。
// ============================================================================
#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace gsv::frontend {

// 与 text_segmentation_method.splits 一致（注意：这是"切句符"集合）
const std::vector<char32_t>& splits_set();

// 与 TextPreprocessor.punctuation 一致（替换连续标点用）
const std::vector<char32_t>& prepunct_set();

// 与 text_segmentation_method.punctuation 一致（cut0/cut1/cut2/cut3 的"纯标点即丢弃"判定）
const std::vector<char32_t>& cutpunct_set();

// 对应 TextPreprocessor.replace_consecutive_punctuation：连续标点折叠为首字符
std::string replace_consecutive_punctuation(std::string_view text);

// 对应 TextPreprocessor.pre_seg_text；未知 method 抛 std::invalid_argument；
// 全部为空文本时抛 std::runtime_error("empty_text")。
std::vector<std::string> preseg_split_text(std::string_view text, bool is_en, std::string_view method);

// ---- 供 golden 单测直接调用的子函数（与 Python 同名）----
std::vector<std::string> seg_split(std::string_view text);              // split()
std::vector<std::string> seg_cut1(std::string_view text);               // cut1 -> 按 "\n" 拆前的结果
std::vector<std::string> seg_split_big_text(std::string_view text, std::size_t max_len = 510);
std::vector<std::string> merge_short_text_in_array(const std::vector<std::string>& texts, std::size_t threshold);
std::string get_first(std::string_view text);

}  // namespace gsv::frontend
