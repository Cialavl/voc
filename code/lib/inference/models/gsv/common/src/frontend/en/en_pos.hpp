// ============================================================================
// src/frontend/en/en_pos.hpp —— nltk PerceptronTagger(averaged_perceptron_tagger_eng) 推理
//
// 严格复刻 nltk 3.10.4：
//   nltk/tag/perceptron.py  PerceptronTagger.normalize / _get_features / tag
//   AveragedPerceptron.predict：scores=defaultdict(float)；按 features 插入顺序累加
//   value*weight；best=max(classes, key=lambda label:(scores[label], label))
// 权重/特征/标签直接来自 out/models/frontend/en/pos_tagger.bin（feat 已按字符串排序，
// 每个 feat 的 (tag,weight) 按 class_id 排序；对同一 label 的累加只与 feature 顺序有关，
// 因此与 Python 的浮点累加顺序逐位一致）。
// ============================================================================
#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "frontend/data/gsvf.hpp"
#include "frontend/frontend_types.hpp"

namespace gsv::frontend::en {

class PosTagger {
public:
    std::optional<Error> load(const data::GsvfFile& file);

    // nltk.tag.pos_tag(tokens): 返回与 tokens 等长的 tag 字符串
    std::optional<Error> tag(const std::vector<std::string>& tokens, std::vector<std::string>* tags) const;

    std::size_t class_count() const noexcept { return classes_.size(); }

private:
    std::string normalize(std::string_view word) const;
    std::string predict(const std::vector<std::string>& features) const;

    std::vector<std::string_view> classes_;
    std::unordered_map<std::string_view, std::pair<std::uint32_t, std::uint32_t>> feat_index_;
    std::span<const std::uint32_t> feat_off_;
    std::span<const std::uint8_t> feat_tag_;
    std::span<const std::uint8_t> feat_w_;
    std::unordered_map<std::string_view, std::uint8_t> tagdict_;
};

}  // namespace gsv::frontend::en
