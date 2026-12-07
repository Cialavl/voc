#include "frontend/en/en_pos.hpp"

#include <cstddef>
#include <cstring>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "frontend/en/en_common.hpp"

namespace gsv::frontend::en {
namespace {

double f64_at(std::span<const std::uint8_t> s, std::size_t index) noexcept {
    if ((index + 1) * sizeof(double) > s.size()) {
        return 0.0;
    }
    double value = 0.0;
    std::memcpy(&value, s.data() + index * sizeof(double), sizeof(value));
    return value;
}

std::string last_n(std::string_view s, std::size_t n) {
    // Python 按码点切片；pos 的输入域是 ASCII token，这里按字节处理即可（见头文件契约）
    if (s.size() <= n) {
        return std::string(s);
    }
    return std::string(s.substr(s.size() - n));
}

}  // namespace

std::optional<Error> PosTagger::load(const data::GsvfFile& file) {
    classes_ = file.string_pool("classes");
    const std::vector<std::string_view> feats = file.string_pool("feat");
    feat_off_ = file.u32_span(file.section("feat_off"));
    feat_tag_ = file.section("feat_tag");
    feat_w_ = file.section("feat_w");
    const std::vector<std::string_view> tagdict_words = file.string_pool("tagdict_word");
    const std::span<const std::uint8_t> tagdict_tag = file.section("tagdict_tag");
    if (classes_.size() != 45 || feats.size() + 1 != feat_off_.size() || tagdict_words.size() != tagdict_tag.size()) {
        return make_error("en_pos_data", "pos_tagger.bin layout mismatch");
    }
    feat_index_.reserve(feats.size());
    for (std::size_t i = 0; i < feats.size(); ++i) {
        feat_index_.emplace(feats[i], std::pair<std::uint32_t, std::uint32_t>(feat_off_[i], feat_off_[i + 1]));
    }
    tagdict_.reserve(tagdict_words.size());
    for (std::size_t i = 0; i < tagdict_words.size(); ++i) {
        tagdict_.emplace(tagdict_words[i], tagdict_tag[i]);
    }
    return std::nullopt;
}

std::string PosTagger::normalize(std::string_view word) const {
    // nltk: if "-" in word and word[0] != "-" -> "!HYPHEN"
    if (word.size() > 1 && word.find('-') != std::string_view::npos && word[0] != '-') {
        return "!HYPHEN";
    }
    // if word.isdigit() and len(word) == 4 -> "!YEAR"
    bool all_digits = !word.empty();
    for (const char ch : word) {
        if (ch < '0' || ch > '9') {
            all_digits = false;
            break;
        }
    }
    if (all_digits && word.size() == 4) {
        return "!YEAR";
    }
    if (!word.empty() && word[0] >= '0' && word[0] <= '9') {
        return "!DIGITS";
    }
    // return word.lower()
    return lower_ascii(word);
}

std::string PosTagger::predict(const std::vector<std::string>& features) const {
    std::vector<double> scores(classes_.size(), 0.0);
    for (const std::string& feature : features) {
        const auto it = feat_index_.find(feature);
        if (it == feat_index_.end()) {
            continue;
        }
        const std::uint32_t begin = it->second.first;
        const std::uint32_t end = it->second.second;
        for (std::uint32_t k = begin; k < end; ++k) {
            const std::uint8_t label = feat_tag_[k];
            scores[label] += f64_at(feat_w_, k);
        }
    }
    std::size_t best = 0;
    for (std::size_t c = 1; c < classes_.size(); ++c) {
        if (scores[c] > scores[best] ||
            (scores[c] == scores[best] && classes_[c] > classes_[best])) {
            best = c;
        }
    }
    return std::string(classes_[best]);
}

std::optional<Error> PosTagger::tag(const std::vector<std::string>& tokens,
                                    std::vector<std::string>* tags) const {
    tags->clear();
    tags->reserve(tokens.size());
    const std::size_t n = tokens.size();
    std::vector<std::string> context;
    context.reserve(n + 4);
    context.emplace_back("-START-");
    context.emplace_back("-START2-");
    for (const std::string& token : tokens) {
        context.emplace_back(normalize(token));
    }
    context.emplace_back("-END-");
    context.emplace_back("-END2-");

    std::string prev = "-START-";
    std::string prev2 = "-START2-";
    for (std::size_t i = 0; i < n; ++i) {
        const std::string& word = tokens[i];
        const auto dict_it = tagdict_.find(word);
        std::string tag;
        if (dict_it != tagdict_.end()) {
            tag = std::string(classes_[dict_it->second]);
        } else {
            const std::string& context_word = context[i + 2];
            // 注意：nltk 的 _get_features(i, word, ...) 里 word 是**原始 token**，
            // 只有 "i suffix"/"i pref1" 用原始 token，其余用 normalize 后的 context。
            std::vector<std::string> features;
            features.reserve(14);
            features.emplace_back("bias");
            features.push_back("i suffix " + last_n(word, 3));
            std::string pref1 = "i pref1 ";
            if (!word.empty()) {
                pref1.push_back(word[0]);
            }
            features.push_back(std::move(pref1));
            features.push_back("i-1 tag " + prev);
            features.push_back("i-2 tag " + prev2);
            features.push_back("i tag+i-2 tag " + prev + " " + prev2);
            features.push_back("i word " + context_word);
            features.push_back("i-1 tag+i word " + prev + " " + context_word);
            features.push_back("i-1 word " + context[i + 1]);
            features.push_back("i-1 suffix " + last_n(context[i + 1], 3));
            features.push_back("i-2 word " + context[i]);
            features.push_back("i+1 word " + context[i + 3]);
            features.push_back("i+1 suffix " + last_n(context[i + 3], 3));
            features.push_back("i+2 word " + context[i + 4]);
            tag = predict(features);
        }
        tags->push_back(std::move(tag));
        prev2 = prev;
        prev = (*tags)[i];
    }
    return std::nullopt;
}

}  // namespace gsv::frontend::en
