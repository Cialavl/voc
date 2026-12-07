#include "frontend/en/en_wordsegment.hpp"

#include <cmath>
#include <cstddef>
#include <cstdlib>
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

bool lexicographic_greater(const std::vector<std::string>& a, const std::vector<std::string>& b) {
    // Python list 比较：逐元素字符串比较，先结束者小
    const std::size_t n = a.size() < b.size() ? a.size() : b.size();
    for (std::size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) {
            return a[i] > b[i];
        }
    }
    return a.size() > b.size();
}

}  // namespace

std::optional<Error> WordSegmenter::load(const data::GsvfFile& file) {
    const std::vector<std::string_view> uni_words = file.string_pool("uni_word");
    const std::span<const std::uint8_t> uni_counts = file.section("uni_count");
    const std::vector<std::string_view> bi_words = file.string_pool("bi_word");
    const std::span<const std::uint8_t> bi_counts = file.section("bi_count");
    const std::span<const std::uint8_t> meta_f = file.section("meta_f");
    const std::span<const std::uint32_t> meta_u = file.u32_span(file.section("meta_u"));
    if (uni_words.size() * sizeof(double) != uni_counts.size() ||
        bi_words.size() * sizeof(double) != bi_counts.size() || meta_u.size() < 3) {
        return make_error("en_wordsegment_data", "wordsegment.bin layout mismatch");
    }
    if (!meta_f.empty()) {
        total_ = f64_at(meta_f, 0);
    }
    limit_ = meta_u[0];
    unigrams_.reserve(uni_words.size());
    for (std::size_t i = 0; i < uni_words.size(); ++i) {
        unigrams_.emplace(uni_words[i], f64_at(uni_counts, i));
    }
    bigrams_.reserve(bi_words.size());
    for (std::size_t i = 0; i < bi_words.size(); ++i) {
        bigrams_.emplace(bi_words[i], f64_at(bi_counts, i));
    }
    return std::nullopt;
}

double WordSegmenter::power10(std::size_t exponent) const {
    // Python: total * 10 ** len(word)；10**n 是 int，与 float 相乘时先转 float（round-to-nearest）。
    // 用 strtod 解析十进制字面量得到正确舍入的 double。
    static const double kTable[25] = {1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,  1e8,
                                      1e9,  1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17,
                                      1e18, 1e19, 1e20, 1e21, 1e22, 1e23, 1e24};
    return kTable[exponent < 25 ? exponent : 24];
}

double WordSegmenter::score(std::string_view word, const std::string* previous) const {
    if (previous == nullptr) {
        const auto it = unigrams_.find(word);
        if (it != unigrams_.end()) {
            return it->second / total_;
        }
        // 10.0 / (total * 10 ** len(word))
        return 10.0 / (total_ * power10(word.size()));
    }
    std::string bigram(*previous);
    bigram.push_back(' ');
    bigram.append(word);
    const auto big = bigrams_.find(bigram);
    if (big != bigrams_.end() && unigrams_.find(*previous) != unigrams_.end()) {
        return big->second / total_ / score(*previous, nullptr);
    }
    return score(word, nullptr);
}

WordSegmenter::SearchResult WordSegmenter::search(std::string_view text, std::string_view previous,
                                                  std::unordered_map<std::string, SearchResult>* memo) const {
    if (text.empty()) {
        return SearchResult{0.0, {}};
    }
    SearchResult best;
    bool have_best = false;
    const std::size_t max_pos = text.size() < limit_ ? text.size() : limit_;
    for (std::size_t pos = 1; pos <= max_pos; ++pos) {
        const std::string_view prefix = text.substr(0, pos);
        const std::string_view suffix = text.substr(pos);
        const std::string previous_str(previous);
        const double prefix_score = std::log10(score(prefix, &previous_str));
        // Python memo key = (suffix, prefix)
        std::string key;
        key.reserve(previous.size() + 1 + suffix.size());
        key.append(previous);
        key.push_back('\x01');
        key.append(suffix);
        const auto it = memo->find(key);
        SearchResult suffix_result;
        if (it != memo->end()) {
            suffix_result = it->second;
        } else {
            suffix_result = search(suffix, prefix, memo);
            memo->emplace(key, suffix_result);
        }
        const double candidate_score = prefix_score + suffix_result.score;
        std::vector<std::string> candidate_words;
        candidate_words.reserve(suffix_result.words.size() + 1);
        candidate_words.emplace_back(prefix);
        candidate_words.insert(candidate_words.end(), suffix_result.words.begin(), suffix_result.words.end());
        if (!have_best || candidate_score > best.score ||
            (candidate_score == best.score && lexicographic_greater(candidate_words, best.words))) {
            best.score = candidate_score;
            best.words = std::move(candidate_words);
            have_best = true;
        }
    }
    return best;
}

std::string WordSegmenter::clean(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    for (std::size_t pos = 0; pos < text.size();) {
        const gsv::utf8::Decoded d = gsv::utf8::decode_at(text, pos);
        pos += d.bytes;
        char32_t cp = d.cp;
        if (cp >= U'A' && cp <= U'Z') {
            cp = cp - U'A' + U'a';
        }
        if ((cp >= U'a' && cp <= U'z') || (cp >= U'0' && cp <= U'9')) {
            out.push_back(static_cast<char>(cp));
        }
    }
    return out;
}

std::vector<std::string> WordSegmenter::segment(std::string_view text) const {
    const std::string cleaned = clean(text);
    std::vector<std::string> out;
    std::unordered_map<std::string, SearchResult> memo;
    const std::size_t kSize = 250;
    std::string prefix;
    for (std::size_t offset = 0; offset < cleaned.size(); offset += kSize) {
        const std::string chunk = cleaned.substr(offset, kSize);
        SearchResult result = search(prefix + chunk, "<s>", &memo);
        std::vector<std::string>& chunk_words = result.words;
        const std::size_t keep = chunk_words.size() < 5 ? chunk_words.size() : 5;
        std::string new_prefix;
        for (std::size_t i = chunk_words.size() - keep; i < chunk_words.size(); ++i) {
            new_prefix += chunk_words[i];
        }
        chunk_words.resize(chunk_words.size() - keep);
        out.insert(out.end(), chunk_words.begin(), chunk_words.end());
        prefix = std::move(new_prefix);
    }
    SearchResult tail = search(prefix, "<s>", &memo);
    out.insert(out.end(), tail.words.begin(), tail.words.end());
    return out;
}

}  // namespace gsv::frontend::en
