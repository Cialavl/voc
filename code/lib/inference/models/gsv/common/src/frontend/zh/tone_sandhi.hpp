// ============================================================================
// src/frontend/zh/tone_sandhi.hpp —— 变调 / 轻声（text/tone_sandhi.py 的 C++ 移植）
//
// 数据：out/models/frontend/zh/tone_sandhi.bin（must_neural 420 / must_not_neural 40 / punc 17）
// 逻辑逐行照抄 GPT_SoVITS/text/tone_sandhi.py:495-774：
//   pre_merge_for_modify: _merge_bu -> _merge_yi -> _merge_reduplication
//                         -> _merge_continuous_three_tones -> _merge_continuous_three_tones_2
//                         -> _merge_er（Python 对中间三步用 try/except，异常时保持上一步结果）
//   modified_tone:        _bu_sandhi -> _yi_sandhi -> _neural_sandhi -> _three_sandhi
// 依赖：Pypinyin（lazy_pinyin FINALS_TONE3）、Jieba（cut_for_search，用于 _split_word）。
// ============================================================================
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

#include "frontend/frontend_types.hpp"
#include "frontend/zh/jieba.hpp"
#include "frontend/zh/pypinyin.hpp"
#include "frontend/zh/zh_internal.hpp"

namespace gsv::frontend::zh {

class ToneSandhi {
public:
    ToneSandhi() = default;

    static std::optional<Error> load(const std::filesystem::path& data_dir, const Pypinyin& pypinyin,
                                     const Jieba& jieba, ToneSandhi* out);

    std::optional<Error> pre_merge_for_modify(std::vector<WordPos>* seg) const;

    // 就地修改 finals；返回 Error 表示数据异常（Python 侧会抛异常/断言失败的情形）。
    std::optional<Error> modified_tone(std::string_view word, std::string_view pos,
                                       std::vector<std::string>* finals) const;

    bool ready() const noexcept { return ready_; }

private:
    static std::vector<WordPos> merge_bu(const std::vector<WordPos>& seg);
    std::optional<std::vector<WordPos>> merge_yi(const std::vector<WordPos>& seg) const;
    static std::vector<WordPos> merge_reduplication(const std::vector<WordPos>& seg);
    std::optional<std::vector<WordPos>> merge_continuous_three_tones(const std::vector<WordPos>& seg) const;
    std::optional<std::vector<WordPos>> merge_continuous_three_tones_2(const std::vector<WordPos>& seg) const;
    static std::vector<WordPos> merge_er(const std::vector<WordPos>& seg);

    std::optional<std::vector<std::string>> split_word(std::string_view word) const;
    bool all_tone_three(const std::vector<std::string>& finals) const;
    static bool is_reduplication(std::string_view word);

    std::optional<Error> bu_sandhi(std::string_view word, std::vector<std::string>* finals) const;
    std::optional<Error> yi_sandhi(std::string_view word, std::vector<std::string>* finals) const;
    std::optional<Error> neural_sandhi(std::string_view word, std::string_view pos,
                                       std::vector<std::string>* finals) const;
    std::optional<Error> three_sandhi(std::string_view word, std::vector<std::string>* finals) const;

    bool in_conv_neural(std::string_view text) const;  // text in must_neural
    bool word_or_last2_in_must_neural(std::string_view word) const;
    bool is_punc(char32_t cp) const;
    static std::optional<Error> set_tone(std::vector<std::string>* finals, std::size_t index, char tone);
    static std::string last2(std::string_view word);
    static bool is_delim(char32_t cp);
    static bool in_charset(char32_t cp, std::u32string_view chars);

    const Pypinyin* pypinyin_ = nullptr;
    const Jieba* jieba_ = nullptr;
    std::unordered_set<std::string> must_neural_;
    std::unordered_set<std::string> must_not_neural_;
    std::vector<char32_t> punc_;
    bool ready_ = false;
};

}  // namespace gsv::frontend::zh
