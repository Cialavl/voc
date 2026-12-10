// ============================================================================
// src/frontend/lang/lang_splitter.hpp —— 语言分段（LangSegmenter 的 C++ 替代）
//
// a) 语义：替代 Python TextPreprocessor.get_phones_and_bert（TTS_infer_pack/TextPreprocessor.py:122-189）
//    中 "zh" 目标走的 else 分支：
//      LangSegmenter.getTexts(text)（GPT_SoVITS/text/LangSegmenter/langsegmenter.py:90-213）
//      -> 相邻同类合并：en+en 合并、非 en+非 en 合并，非 en 的目标语种统一记为用户语言
//    最终只区分 en / 非 en 两类（LangPiece::is_en），段文本序列与 Python 完全一致。
//
//    内部完整复刻 split-lang 2.1.1 的 LangSplitter.split_by_lang（pre_split -> budoux 中日分词
//    -> 语言检测 -> 多轮 merge -> punctuation/newline 合并 -> zh_ja 特判），并复刻
//    LangSegmenter.getTexts 的 digit 归属 / full_en 覆盖 / ja-ko 二次切分 / x -> full_cjk 过滤
//    / x 语言回填。语言检测用「规则检测器 + fasttext 快照兜底表」（见 lang_detector.hpp）。
//
// b) 输入输出：
//      text : UTF-8（调用方需先执行 get_phones_and_bert 的 re.sub(r' {2,}', ' ', text)；
//             本函数不折叠空格，因为 golden 的 langsegments 也是对未折叠文本采集的，
//             而且 LangSplitter.pre_split 自身会 strip 首尾空白）
//      out  : 顺序段列表；相邻段的 is_en 一定不同（已合并）；按序拼接 == 原文本（去首尾空白），
//             例外是 Python 的 x 语言 full_cjk 过滤会删掉少量字符（如 ￥/♥/°C），与 Python 一致。
//
// c) 错误：仅数据缺失/格式错误时返回 Error{code="frontend_data"}；空文本返回空列表（Python 会在
//    split_by_lang 内 IndexError，上层 process/pre_seg 已过滤空文本）。
// d) 性能：lang.bin 只解析一次（按 data.dir() 进程级缓存），之后每次调用只做码点级字符串运算。
// ============================================================================
#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "frontend/data/gsvf.hpp"
#include "frontend/frontend_types.hpp"
#include "frontend/lang/lang_detector.hpp"

namespace gsv::frontend {

// 语言分段（LangSegmenter.getTexts + 相邻同类合并）。见文件头 a) 的语义说明。
enum class LangSplitMode { merge_non_english, force_chinese, force_japanese, force_korean, detect };

std::optional<Error> lang_split(std::string_view text, const data::FrontendData& data,
                                std::vector<LangPiece>* out,
                                LangSplitMode mode = LangSplitMode::merge_non_english);

// 同上，但使用外部语言检测器（测试/未来 fasttext 实现注入用；生产路径用 lang_split）。
std::optional<Error> lang_split_with_detector(std::string_view text, const data::FrontendData& data,
                                              const lang::LangDetector& detector,
                                              std::vector<LangPiece>* out);

}  // namespace gsv::frontend
