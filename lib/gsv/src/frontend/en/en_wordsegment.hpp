// ============================================================================
// src/frontend/en/en_wordsegment.hpp —— wordsegment 1.3.1 的等价移植
//
// 严格复刻 wordsegment/__init__.py：
//   score(word, previous=None)：unigram 概率 / stupid backoff bigram / OOV 长度惩罚
//   isegment(text)：clean -> 按 250 字符分块递归 search（prefix 保留最后 5 词）
//   divide(limit=24)、search 的 max((prefix_score+suffix_score, [prefix]+words)) 元组比较
//   全部用 double（Python float 是 f64），log10 走 C 运行库（与 CPython 同）。
// ============================================================================
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "frontend/data/gsvf.hpp"
#include "frontend/frontend_types.hpp"

namespace gsv::frontend::en {

class WordSegmenter {
public:
    std::optional<Error> load(const data::GsvfFile& file);

    // wordsegment.segment(text)
    std::vector<std::string> segment(std::string_view text) const;

    // wordsegment.clean(text)
    static std::string clean(std::string_view text);

    // 供单测
    double score(std::string_view word, const std::string* previous) const;

private:
    struct SearchResult {
        double score = 0.0;
        std::vector<std::string> words;
    };
    SearchResult search(std::string_view text, std::string_view previous,
                        std::unordered_map<std::string, SearchResult>* memo) const;
    double power10(std::size_t exponent) const;

    std::unordered_map<std::string_view, double> unigrams_;
    std::unordered_map<std::string_view, double> bigrams_;
    double total_ = 1024908267229.0;
    std::size_t limit_ = 24;
};

}  // namespace gsv::frontend::en
