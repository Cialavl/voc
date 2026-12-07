// ============================================================================
// src/frontend/zh/zh_normalize.hpp —— 中文文本规范化（TextNormalizer 全链）
//
// 对应 Python（GPT-SoVITS v5，chinese2 路径）：
//   cleaner.clean_text(text, "zh", version) 得到的 norm_text
//     = clean_text 的 special 预处理（仅 zh：￥ -> ',', ^ -> ','，命中即止）
//       -> chinese2.text_normalize(text)
//          = [TextNormalizer._split 分句
//             -> 每句 normalize_sentence（t2s / 全角转半角 / 日期 / 时间 / 温度 /
//                单位 / 四则 / 次方 / 分数 / 百分比 / 手机 / 固话 / 范围 / 负整数 /
//                版本号 / 小数 / 量词 / 编号 / 普通数字 / _post_replace）
//             -> replace_punctuation（嗯->恩、呣->母、rep_map、字符过滤）]
//          -> replace_consecutive_punctuation（连续标点只留第一个）
//
// 数据（data_dir = out/models/frontend）：
//   zh_norm.bin（kind=3）：t2s / F2H / digits / units / measure / post_replace /
//                          rep_map / special 表。全部表在首次调用时加载并缓存。
//   正则表达式不放进数据（Python re 语义无法用 std::regex 精确复刻，尤其 lookbehind），
//   因此本模块按 zh/rules.json 记录的 pattern 逐条手写等价匹配器（见 .cpp）。
//
// 语义约定：
//   * 输入/输出均为 UTF-8；内部按码点（std::u32string）处理，与 Python str 索引一致。
//   * 与 Python 一致：replace_measure 是无边界子串替换、RE_TEMPERATURE 的单位恒读“度”、
//     RE_TIME_RANGE 的“半”判断用第一段分钟（bug）、空结果合法（如 "café" -> ""）——
//     后者在 Python 侧要到 BERT 阶段才报错，本函数只负责 norm_text，返回空串不算错误。
//   * 错误只来自数据加载（code="zh_norm_data"）；文本本身任何输入都不会抛错。
// ============================================================================
#pragma once

#include <optional>
#include <string>
#include <string_view>

#include "frontend/data/gsvf.hpp"
#include "frontend/frontend_types.hpp"

namespace gsv::frontend {

// 中文规范化入口：text -> norm_text（UTF-8）。
// 前置条件：data 必须是 FrontendData::open() 成功后的对象（data.dir() 下存在 zh_norm.bin）。
// 返回 nullopt 表示成功；失败时返回 Error{code="zh_norm_data", message=..., repro=文本前缀}。
std::optional<Error> zh_text_normalize(std::string_view text, const data::FrontendData& data,
                                       std::string* norm_out);

std::optional<Error> yue_text_normalize(std::string_view text, const data::FrontendData& data,
                                       std::string* norm_out);

}  // namespace gsv::frontend
