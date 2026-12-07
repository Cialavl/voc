#include "frontend/en/en_g2p.hpp"

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include "frontend/en/en_common.hpp"
#include "frontend/en/en_data.hpp"
#include "frontend/en/en_tokenizer.hpp"

namespace gsv::frontend::en {
namespace {

bool has_ascii_lower_letter(std::string_view s) noexcept {
    for (const char ch : s) {
        if (ch >= 'a' && ch <= 'z') {
            return true;
        }
    }
    return false;
}

bool is_voiceless_ending(std::string_view phone) noexcept {
    return phone == "P" || phone == "T" || phone == "K" || phone == "F" || phone == "TH" || phone == "HH";
}

bool is_sibilant_ending(std::string_view phone) noexcept {
    return phone == "S" || phone == "Z" || phone == "SH" || phone == "ZH" || phone == "CH" || phone == "JH";
}

}  // namespace

std::optional<Error> EnglishG2p::load(const EnModels& models) {
    models_ = &models;
    return std::nullopt;
}

std::optional<Error> EnglishG2p::qryword(std::string_view o_word, std::vector<std::string>* phones) const {
    phones->clear();
    const std::string word = lower_ascii(o_word);

    // 查字典（单字母除外）
    if (word.size() > 1 && models_->cmu.contains(word)) {
        std::vector<std::string_view> pron;
        if (!models_->cmu.first_pron(word, &pron)) {
            return make_error("en_g2p_dict", "cmu lookup failed", word);
        }
        for (const std::string_view ph : pron) {
            phones->emplace_back(ph);
        }
        return std::nullopt;
    }

    // 单词仅首字母大写时查找姓名字典
    if (istitle_ascii(o_word) && models_->namedict.contains(word)) {
        std::vector<std::string_view> pron;
        if (!models_->namedict.first_pron(word, &pron)) {
            return make_error("en_g2p_dict", "namedict lookup failed", word);
        }
        for (const std::string_view ph : pron) {
            phones->emplace_back(ph);
        }
        return std::nullopt;
    }

    // oov 长度小于等于 3 直接读字母
    if (word.size() <= 3) {
        for (std::size_t pos = 0; pos < word.size();) {
            const gsv::utf8::Decoded d = gsv::utf8::decode_at(word, pos);
            pos += d.bytes;
            const char32_t w = d.cp;
            if (w == U'a') {
                phones->emplace_back("EY1");
            } else if (!is_ascii_alpha(w)) {
                phones->emplace_back(gsv::utf8::encode(w));
            } else {
                const std::string letter = gsv::utf8::encode(w);
                std::vector<std::string_view> pron;
                if (!models_->cmu.first_pron(letter, &pron)) {
                    return make_error("en_g2p_letter", "missing single-letter cmudict entry", letter);
                }
                for (const std::string_view ph : pron) {
                    phones->emplace_back(ph);
                }
            }
        }
        return std::nullopt;
    }

    // 尝试分离所有格 ^([a-z]+)('s)$
    if (word.size() >= 3 && ends_with(word, "'s")) {
        bool prefix_ok = true;
        for (std::size_t i = 0; i + 2 < word.size(); ++i) {
            if (word[i] < 'a' || word[i] > 'z') {
                prefix_ok = false;
                break;
            }
        }
        if (prefix_ok) {
            if (auto err = qryword(std::string_view(word).substr(0, word.size() - 2), phones);
                err.has_value()) {
                return err;
            }
            if (phones->empty()) {
                return make_error("en_g2p_possessive", "empty possessive base pronunciation", word);
            }
            const std::string& last = phones->back();
            if (is_voiceless_ending(last)) {
                phones->emplace_back("S");
            } else if (is_sibilant_ending(last)) {
                phones->emplace_back("AH0");
                phones->emplace_back("Z");
            } else {
                phones->emplace_back("Z");
            }
            return std::nullopt;
        }
    }

    // 尝试进行分词，应对复合词
    const std::vector<std::string> comps = models_->wordsegment.segment(word);
    if (comps.size() == 1) {
        const std::vector<std::string> pred = models_->neural.predict(word);
        for (const std::string& ph : pred) {
            phones->emplace_back(ph);
        }
        return std::nullopt;
    }
    for (const std::string& comp : comps) {
        std::vector<std::string> sub;
        if (auto err = qryword(comp, &sub); err.has_value()) {
            return err;
        }
        phones->insert(phones->end(), sub.begin(), sub.end());
    }
    return std::nullopt;
}

std::optional<Error> EnglishG2p::g2p(std::string_view norm_text, std::vector<std::string>* symbols) const {
    symbols->clear();
    const std::vector<std::string> tokens = tweet_tokenize(norm_text);
    std::vector<std::string> tags;
    if (auto err = models_->pos.tag(tokens, &tags); err.has_value()) {
        return err;
    }
    std::vector<std::string> prons;
    prons.reserve(tokens.size() * 4);
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        const std::string& o_word = tokens[i];
        const std::string& pos = tags[i];
        const std::string word = lower_ascii(o_word);
        std::vector<std::string> pron;
        if (!has_ascii_lower_letter(word)) {
            pron.emplace_back(word);
        } else if (word.size() == 1) {
            if (o_word == "A") {
                pron.emplace_back("EY1");
            } else {
                std::vector<std::string_view> base;
                if (!models_->cmu.first_pron(word, &base)) {
                    return make_error("en_g2p_letter", "missing single-letter cmudict entry", word);
                }
                for (const std::string_view ph : base) {
                    pron.emplace_back(ph);
                }
            }
        } else {
            const HomoEntry* homograph = models_->homographs.find(word);
            if (homograph != nullptr) {
                const std::string& pos1 = homograph->pos1;
                const bool pos_starts = pos.size() >= pos1.size() && pos.compare(0, pos1.size(), pos1) == 0;
                const bool pos_is_prefix = pos.size() < pos1.size() && pos1.compare(0, pos.size(), pos) == 0;
                if (pos_starts || pos_is_prefix) {
                    pron = homograph->pron1;
                } else {
                    pron = homograph->pron2;
                }
            } else if (auto err = qryword(o_word, &pron); err.has_value()) {
                return err;
            }
        }
        for (std::string& ph : pron) {
            prons.push_back(std::move(ph));
        }
        prons.emplace_back(" ");
    }
    if (!prons.empty()) {
        prons.pop_back();
    }
    const SymbolTable& symbols_table = SymbolTable::instance();
    symbols->reserve(prons.size());
    for (std::string& ph : prons) {
        if (ph == " " || ph == "<pad>" || ph == "UW" || ph == "</s>" || ph == "<s>") {
            continue;
        }
        if (ph == "<unk>") {
            ph = "UNK";
        }
        if (symbols_table.contains(ph)) {
            symbols->push_back(ph);
        } else if (ph == "'") {
            symbols->push_back("-");
        }
        // 其余：replace_phs 丢弃
    }
    return std::nullopt;
}

}  // namespace gsv::frontend::en
