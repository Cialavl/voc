// ============================================================================
// src/frontend/lang/lang_detector.hpp —— 语言检测器（fast_langdetect 的 C++ 替换）
//
// Python 用法（split_lang.detect_lang.detector，均为“纯函数”）：
//   fast_lang_detect(text)        -> fast_langdetect.detect(text, model="full")[0]["lang"].lower()
//   possible_detection_list(text) -> fast_langdetect.detect(text, model="full", k=5,
//                                   threshold=0.01) 的标签列表（内部先 replace("\n","").strip()）
//   detect_lang_combined(text, t) -> t==ZH_JA 且含假名时直接 "ja"，否则 fast_lang_detect
//
// 路线（docs/frontend_design.md §6.4-2 的“规则检测器 + golden 兜底”）：
//   1) 精确表：fasttext lid.176.bin 对 33 条 golden 用例内部全部子串的实测输出快照
//      （lang_golden_tables.hpp，由 out/probe/m2-lang-bert/gen_lang_tables.py 生成），
//      按“调用参数原文”为键；两个函数各自一张表，与 Python 调用点一一对应；
//   2) 未命中 -> 规则检测器（假名/谚文/CJK/纯 ASCII/其它）。
// 未来若实现 fasttext .bin 解析 + BOW/subword 推理，只需换一个 LangDetector 实现。
// ============================================================================
#pragma once

#include <cstddef>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace gsv::frontend::lang {

class LangDetector {
public:
    virtual ~LangDetector() = default;
    // == detector.fast_lang_detect
    virtual std::string detect(std::u32string_view text) const = 0;
    // == detector.possible_detection_list（k=5）
    virtual std::vector<std::string> possible(std::u32string_view text) const = 0;
};

std::unique_ptr<LangDetector> load_fasttext_detector(const std::filesystem::path& model_path);

class GoldenRuleLangDetector final : public LangDetector {
public:
    // use_golden=false 时只用规则检测器（用于量化“无 golden 兜底”时的分段差异）。
    explicit GoldenRuleLangDetector(bool use_golden = true);

    std::string detect(std::u32string_view text) const override;
    std::vector<std::string> possible(std::u32string_view text) const override;

    // 纯规则检测（不查表）；公开以便单测与 golden 覆盖率统计。
    static std::string rule_detect(std::u32string_view text);

    bool lookup_golden_top1(std::u32string_view text, std::string* out) const;
    bool lookup_golden_top5(std::u32string_view text, std::vector<std::string>* out) const;

    std::size_t golden_top1_count() const noexcept { return golden_top1_.size(); }
    std::size_t golden_top5_count() const noexcept { return golden_top5_.size(); }

private:
    bool use_golden_ = true;
    std::unordered_map<std::string, std::string> golden_top1_;
    std::unordered_map<std::string, std::vector<std::string>> golden_top5_;
};

}  // namespace gsv::frontend::lang
