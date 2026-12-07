// ============================================================================
// src/frontend/zh/polyphone_dict.cpp —— G2PW 词典模式（pypinyin 兜底，不跑 ONNX）
// ============================================================================
#include "frontend/zh/polyphone_dict.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_set>

#include "frontend/zh/g2pw_onnx.hpp"
#include "frontend/zh/s2tw_char_map.hpp"

namespace gsv::frontend::zh {
namespace {

std::vector<std::uint32_t> copy_u32(const data::GsvfFile& file, std::string_view name) {
    const std::span<const std::uint32_t> span = file.u32_span(file.section(name));
    return std::vector<std::uint32_t>(span.begin(), span.end());
}

// OpenCC("s2tw") 单字映射（norm 域 U+4E00..U+9FA5；其余字保持原样）。
char32_t s2tw_char(char32_t cp) {
    const auto& table = generated::kS2twChars;
    auto it = std::lower_bound(table.begin(), table.end(), cp,
                               [](const std::pair<char32_t, char32_t>& item, char32_t value) {
                                   return item.first < value;
                               });
    if (it != table.end() && it->first == cp) {
        return it->second;
    }
    return cp;
}

}  // namespace

int PolyphoneDict::find_cp(const std::vector<std::uint32_t>& sorted, char32_t cp) {
    const std::uint32_t value = static_cast<std::uint32_t>(cp);
    const auto it = std::lower_bound(sorted.begin(), sorted.end(), value);
    if (it != sorted.end() && *it == value) {
        return static_cast<int>(it - sorted.begin());
    }
    return -1;
}

PolyphoneDict::PolyphoneDict() = default;
PolyphoneDict::~PolyphoneDict() = default;
PolyphoneDict::PolyphoneDict(PolyphoneDict&&) noexcept = default;
PolyphoneDict& PolyphoneDict::operator=(PolyphoneDict&&) noexcept = default;

std::optional<Error> PolyphoneDict::load(const std::filesystem::path& data_dir, PolyphoneDict* out) {
    out->ready_ = false;
    const std::filesystem::path g2pw = data_dir / "g2pw";

    // ---- bopomofo2pinyin.bin ----
    {
        if (auto err = data::GsvfFile::open(g2pw / "bopomofo2pinyin.bin", &out->bopomofo_file_)) {
            return err;
        }
        if (out->bopomofo_file_.kind() != 12) {
            return make_error("zh_g2pw_data", "g2pw/bopomofo2pinyin.bin kind != 12");
        }
        const std::vector<std::string_view> bopomofo = out->bopomofo_file_.string_pool("bopomofo");
        const std::vector<std::string_view> pinyin = out->bopomofo_file_.string_pool("pinyin");
        if (bopomofo.empty() || bopomofo.size() != pinyin.size()) {
            return make_error("zh_g2pw_data", "g2pw/bopomofo2pinyin.bin pools mismatch");
        }
        for (std::size_t i = 0; i < bopomofo.size(); ++i) {
            out->bopomofo2pinyin_.emplace(std::string(bopomofo[i]), pinyin[i]);
        }
    }

    // ---- chars.bin（polyphonic_chars_new = chars - non_poly） ----
    {
        if (auto err = data::GsvfFile::open(g2pw / "chars.bin", &out->chars_file_)) {
            return err;
        }
        if (out->chars_file_.kind() != 10) {
            return make_error("zh_g2pw_data", "g2pw/chars.bin kind != 10");
        }
        std::vector<std::uint32_t> chars = copy_u32(out->chars_file_, "chars");
        if (chars.empty()) {
            return make_error("zh_g2pw_data", "g2pw/chars.bin chars empty");
        }
        std::unordered_set<std::uint32_t> non_poly;
        for (const std::string_view item : out->chars_file_.string_pool("non_poly")) {
            for (const char32_t cp : to_cps(item)) {
                non_poly.insert(static_cast<std::uint32_t>(cp));
            }
        }
        out->poly_cps_.reserve(chars.size());
        for (const std::uint32_t cp : chars) {
            if (non_poly.find(cp) == non_poly.end()) {
                out->poly_cps_.push_back(cp);
            }
        }
        std::sort(out->poly_cps_.begin(), out->poly_cps_.end());
    }

    // ---- monophonic.bin（再按 Python 的 non_mono 弹出） ----
    {
        if (auto err = data::GsvfFile::open(g2pw / "monophonic.bin", &out->mono_file_)) {
            return err;
        }
        if (out->mono_file_.kind() != 11) {
            return make_error("zh_g2pw_data", "g2pw/monophonic.bin kind != 11");
        }
        const std::vector<std::uint32_t> cps = copy_u32(out->mono_file_, "cp");
        const std::vector<std::string_view> bopomofo = out->mono_file_.string_pool("bopomofo");
        const std::vector<std::uint32_t> ids = copy_u32(out->mono_file_, "bopomofo_id");
        if (cps.empty() || cps.size() != ids.size() || bopomofo.empty()) {
            return make_error("zh_g2pw_data", "g2pw/monophonic.bin arrays mismatch");
        }
        std::unordered_set<std::uint32_t> non_mono;
        for (const std::string_view item : out->chars_file_.string_pool("non_mono")) {
            for (const char32_t cp : to_cps(item)) {
                non_mono.insert(static_cast<std::uint32_t>(cp));
            }
        }
        std::vector<std::pair<std::uint32_t, std::string>> entries;
        entries.reserve(cps.size());
        for (std::size_t i = 0; i < cps.size(); ++i) {
            if (non_mono.find(cps[i]) != non_mono.end()) {
                continue;
            }
            const std::string_view bopo = bopomofo[ids[i]];
            if (bopo.size() < 2) {
                return make_error("zh_g2pw_data", "g2pw/monophonic.bin bopomofo too short");
            }
            const char tone = bopo.back();
            const std::string_view base = bopo.substr(0, bopo.size() - 1);
            const auto it = out->bopomofo2pinyin_.find(std::string(base));
            if (it == out->bopomofo2pinyin_.end()) {
                return make_error("zh_g2pw_data", "g2pw monophonic bopomofo not convertible",
                                  std::string(bopo));
            }
            std::string pinyin(it->second);
            pinyin.push_back(tone);
            entries.emplace_back(cps[i], std::move(pinyin));
        }
        std::sort(entries.begin(), entries.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        out->mono_cps_.reserve(entries.size());
        out->mono_pinyin_.reserve(entries.size());
        for (auto& entry : entries) {
            out->mono_cps_.push_back(entry.first);
            out->mono_pinyin_.push_back(std::move(entry.second));
        }
    }

    // ---- char_bopomofo.bin（只做成员判定） ----
    {
        if (auto err = data::GsvfFile::open(g2pw / "char_bopomofo.bin", &out->char_bopomofo_file_)) {
            return err;
        }
        if (out->char_bopomofo_file_.kind() != 14) {
            return make_error("zh_g2pw_data", "g2pw/char_bopomofo.bin kind != 14");
        }
        out->char_bopomofo_cps_ = copy_u32(out->char_bopomofo_file_, "cp");
        if (out->char_bopomofo_cps_.empty()) {
            return make_error("zh_g2pw_data", "g2pw/char_bopomofo.bin cp empty");
        }
        std::sort(out->char_bopomofo_cps_.begin(), out->char_bopomofo_cps_.end());
    }

    // ---- polyphonic_words.bin ----
    {
        if (auto err = data::GsvfFile::open(g2pw / "polyphonic_words.bin", &out->words_file_)) {
            return err;
        }
        if (out->words_file_.kind() != 13) {
            return make_error("zh_g2pw_data", "g2pw/polyphonic_words.bin kind != 13");
        }
        out->word_pool_ = out->words_file_.string_pool("word");
        out->word_cp_off_ = out->words_file_.u32_span(out->words_file_.section("word_cp_off"));
        out->word_cps_ = out->words_file_.u32_span(out->words_file_.section("word_cps"));
        out->word_off_ = out->words_file_.u32_span(out->words_file_.section("word_off"));
        out->word_ids_ = out->words_file_.u32_span(out->words_file_.section("word_ids"));
        out->prons_ = out->words_file_.string_pool("pron");
        out->single_cp_ = copy_u32(out->words_file_, "single_cp");
        out->single_pron_ = copy_u32(out->words_file_, "single_pron");
        out->word_count_ = out->word_pool_.size();
        if (out->word_count_ == 0 || out->word_cp_off_.size() != out->word_count_ + 1 ||
            out->word_off_.size() != out->word_count_ + 1 ||
            out->word_cps_.size() != out->word_ids_.size() || out->prons_.empty() ||
            out->single_cp_.size() != out->single_pron_.size()) {
            return make_error("zh_g2pw_data", "g2pw/polyphonic_words.bin arrays mismatch");
        }
        for (std::size_t i = 1; i < out->word_count_; ++i) {
            if (!(out->word_pool_[i - 1] < out->word_pool_[i])) {
                return make_error("zh_g2pw_data", "g2pw/polyphonic_words.bin word pool not sorted");
            }
        }
        for (const std::uint32_t id : out->word_ids_) {
            if (id >= out->prons_.size()) {
                return make_error("zh_g2pw_data", "g2pw/polyphonic_words.bin pron id out of range");
            }
        }
        for (const std::uint32_t id : out->single_pron_) {
            if (id >= out->prons_.size()) {
                return make_error("zh_g2pw_data", "g2pw/polyphonic_words.bin single pron out of range");
            }
        }
    }

    out->ready_ = true;

    // 可选：G2PW ONNX（onnxruntime 动态加载；GSV_G2PW=off 时强制词典模式）
    const char* mode = std::getenv("GSV_G2PW");
    if (mode == nullptr || std::string_view(mode) != "off") {
        std::unique_ptr<G2PWOnnx> onnx;
        if (auto err = G2PWOnnx::load(data_dir, &onnx)) {
            // 数据/运行库缺失时回退词典模式；GSV_G2PW_DEBUG=1 时打印原因
            if (std::getenv("GSV_G2PW_DEBUG") != nullptr) {
                std::fprintf(stderr, "[g2pw] ONNX 不可用，回退词典模式: %s (%s)\n", err->code.c_str(),
                             err->message.c_str());
            }
        } else {
            out->onnx_ = std::move(onnx);
            if (std::getenv("GSV_G2PW_DEBUG") != nullptr) {
                std::fprintf(stderr, "[g2pw] ONNX 已启用\n");
            }
        }
    }
    return std::nullopt;
}

bool PolyphoneDict::is_polyphonic_char(char32_t cp) const {
    return find_cp(poly_cps_, cp) >= 0;
}

bool PolyphoneDict::is_char_bopomofo(char32_t cp) const {
    return find_cp(char_bopomofo_cps_, cp) >= 0;
}

bool PolyphoneDict::monophonic_pinyin(char32_t cp, std::string* pinyin) const {
    const int idx = find_cp(mono_cps_, cp);
    if (idx < 0) {
        return false;
    }
    if (pinyin != nullptr) {
        *pinyin = mono_pinyin_[static_cast<std::size_t>(idx)];
    }
    return true;
}

std::optional<Error> PolyphoneDict::predict(const std::vector<std::string_view>& sentences,
                                            const Pypinyin& pypinyin,
                                            std::vector<std::vector<std::string>>* out) const {
    if (!ready_) {
        return make_error("zh_g2pw", "PolyphoneDict not loaded");
    }
    out->clear();
    out->reserve(sentences.size());
    for (const std::string_view sentence : sentences) {
        const std::vector<char32_t> cps = to_cps(sentence);
        std::vector<std::string> flat;
        if (auto err = pypinyin.sentence_tone3(sentence, &flat)) {
            return err;
        }
        if (flat.size() != cps.size()) {
            // Python 侧会 IndexError（例如 g2p 段里出现多字符非汉字连续段）；
            // 前端 norm_text 域不会出现，这里显式报错而不是越界。
            return make_error("zh_g2pw_index", "pypinyin flat size != char count", std::string(sentence));
        }

        // 与 Python 一致：OpenCC("s2tw") 后再做多音字判定/模型查询（pypinyin 仍用简体句子）。
        std::vector<char32_t> converted(cps.size());
        std::vector<std::size_t> poly_indices;
        for (std::size_t i = 0; i < cps.size(); ++i) {
            converted[i] = s2tw_char(cps[i]);
            if (is_polyphonic_char(converted[i])) {
                poly_indices.push_back(i);
            }
        }

        std::vector<std::string> model_pred;
        if (onnx_ != nullptr && !poly_indices.empty()) {
            // Python: polyphonic_context_chars=16，窗口为 [first-16, last+16)（按码点）
            constexpr std::int32_t kContextChars = 16;
            const std::size_t left = poly_indices.front() > static_cast<std::size_t>(kContextChars)
                                         ? poly_indices.front() - static_cast<std::size_t>(kContextChars)
                                         : 0;
            const std::size_t right = std::min(
                converted.size(), poly_indices.back() + static_cast<std::size_t>(kContextChars) + 1);
            std::vector<char32_t> window_cps(converted.begin() + static_cast<std::ptrdiff_t>(left),
                                             converted.begin() + static_cast<std::ptrdiff_t>(right));
            std::string window_text = utf8::from_codepoints(window_cps);
            std::vector<std::int32_t> queries;
            queries.reserve(poly_indices.size());
            for (const std::size_t index : poly_indices) {
                queries.push_back(static_cast<std::int32_t>(index - left));
            }
            if (auto err = onnx_->predict(window_text, queries, &model_pred)) {
                if (std::getenv("GSV_G2PW_DEBUG") != nullptr) {
                    std::fprintf(stderr, "[g2pw] predict 失败，本句回退 pypinyin: %s (%s)\n", err->code.c_str(),
                                 err->message.c_str());
                }
                model_pred.clear();  // 推理失败：该句退回 pypinyin（与缺少 ONNX 时的 dict 模式一致）
            }
        }

        std::vector<std::string> result;
        result.reserve(cps.size());
        std::size_t poly_rank = 0;
        for (std::size_t i = 0; i < cps.size(); ++i) {
            const char32_t c2 = converted[i];
            std::string mono;
            if (is_polyphonic_char(c2)) {
                const std::size_t rank = poly_rank++;
                if (rank < model_pred.size() && !model_pred[rank].empty()) {
                    result.push_back(model_pred[rank]);
                } else {
                    result.push_back(flat[i]);
                }
            } else if (monophonic_pinyin(c2, &mono)) {
                result.push_back(std::move(mono));
            } else if (is_char_bopomofo(c2)) {
                result.push_back(flat[i]);
            } else {
                result.push_back(flat[i]);
            }
        }
        out->push_back(std::move(result));
    }
    return std::nullopt;
}

bool PolyphoneDict::lookup_word_pinyins(std::string_view word, std::vector<std::string>* out) const {
    // 在按码点排序的 word_cps 上二分（word_pool 已按字符串升序）。
    std::size_t lo = 0;
    std::size_t hi = word_count_;
    while (lo < hi) {
        const std::size_t mid = lo + (hi - lo) / 2;
        if (word_pool_[mid] < word) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if (lo >= word_count_ || word_pool_[lo] != word) {
        return false;
    }
    const std::size_t begin = word_off_[lo];
    const std::size_t end = word_off_[lo + 1];
    out->clear();
    for (std::size_t k = begin; k < end; ++k) {
        out->emplace_back(prons_[word_ids_[k]]);
    }
    return true;
}

std::optional<Error> PolyphoneDict::correct_pronunciation(std::string_view word,
                                                          std::vector<std::string>* pinyins) const {
    if (!ready_) {
        return make_error("zh_g2pw", "PolyphoneDict not loaded");
    }
    std::vector<std::string> replacement;
    if (lookup_word_pinyins(word, &replacement)) {
        *pinyins = std::move(replacement);
        return std::nullopt;
    }
    // pp_dict.get(word) == "": 逐字查 3 个单字键回退
    const std::vector<char32_t> cps = to_cps(word);
    if (pinyins->size() < cps.size()) {
        return make_error("zh_g2pw", "word_pinyins shorter than word", std::string(word));
    }
    for (std::size_t idx = 0; idx < cps.size(); ++idx) {
        for (std::size_t k = 0; k < single_cp_.size(); ++k) {
            if (single_cp_[k] == static_cast<std::uint32_t>(cps[idx])) {
                (*pinyins)[idx] = std::string(prons_[single_pron_[k]]);
                break;
            }
        }
    }
    return std::nullopt;
}

}  // namespace gsv::frontend::zh
