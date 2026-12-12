module;
// ============================================================================
// src/frontend/zh/tone_sandhi.cpp —— 变调 / 轻声
// ============================================================================

module gsv.frontend;
import std;
import gsv.frontend.utf8;
import gsv.frontend.zh;

extern "C++" {
namespace gsv::frontend::zh {
namespace {

std::size_t cp_index_of(std::string_view word, char32_t target) {
    const std::vector<char32_t> cps = utf8::to_codepoints(word);
    for (std::size_t i = 0; i < cps.size(); ++i) {
        if (cps[i] == target) {
            return i;
        }
    }
    return static_cast<std::size_t>(-1);
}

bool starts_with_cps(std::string_view word, std::string_view prefix) {
    const std::vector<char32_t> w = utf8::to_codepoints(word);
    const std::vector<char32_t> p = utf8::to_codepoints(prefix);
    if (w.size() < p.size()) {
        return false;
    }
    for (std::size_t i = 0; i < p.size(); ++i) {
        if (w[i] != p[i]) {
            return false;
        }
    }
    return true;
}

}  // namespace

std::optional<Error> ToneSandhi::load(const std::filesystem::path& data_dir, const Pypinyin& pypinyin,
                                      const Jieba& jieba, ToneSandhi* out) {
    out->ready_ = false;
    data::GsvfFile file;
    if (auto err = data::GsvfFile::open(data_dir / "zh" / "tone_sandhi.bin", &file)) {
        return err;
    }
    if (file.kind() != 5) {
        return make_error("zh_tone_sandhi_data", "zh/tone_sandhi.bin kind != 5");
    }
    for (const std::string_view item : file.string_pool("must_neural")) {
        out->must_neural_.emplace(item);
    }
    for (const std::string_view item : file.string_pool("must_not_neural")) {
        out->must_not_neural_.emplace(item);
    }
    for (const std::string_view item : file.string_pool("punc")) {
        for (const char32_t cp : utf8::to_codepoints(item)) {
            out->punc_.push_back(cp);
        }
    }
    if (out->must_neural_.empty() || out->must_not_neural_.empty() || out->punc_.empty()) {
        return make_error("zh_tone_sandhi_data", "zh/tone_sandhi.bin pools empty");
    }
    out->pypinyin_ = &pypinyin;
    out->jieba_ = &jieba;
    out->ready_ = true;
    return std::nullopt;
}

std::optional<Error> ToneSandhi::set_tone(std::vector<std::string>* finals, std::size_t index, char tone) {
    if (index >= finals->size() || (*finals)[index].empty()) {
        return make_error("zh_tone_sandhi", "finals entry empty/out of range");
    }
    (*finals)[index].back() = tone;
    return std::nullopt;
}

std::string ToneSandhi::last2(std::string_view word) {
    const std::vector<char32_t> cps = utf8::to_codepoints(word);
    if (cps.size() <= 2) {
        return std::string(word);
    }
    return utf8::from_codepoints(std::vector<char32_t>(cps.end() - 2, cps.end()));
}

bool ToneSandhi::in_charset(char32_t cp, std::u32string_view chars) {
    for (const char32_t c : chars) {
        if (c == cp) {
            return true;
        }
    }
    return false;
}

bool ToneSandhi::is_delim(char32_t cp) {
    return in_charset(cp, U"\u5427\u5462\u54C8\u554A\u5450\u567B\u561B\u5416\u55E8\u5450\u54E6\u54D2\u989D\u6EF4\u54E9\u54DF\u55BD\u54D7\u8036\u55D4\u8BF6");
}

bool ToneSandhi::in_conv_neural(std::string_view text) const {
    return must_neural_.find(std::string(text)) != must_neural_.end();
}

bool ToneSandhi::word_or_last2_in_must_neural(std::string_view word) const {
    return in_conv_neural(word) || in_conv_neural(last2(word));
}

bool ToneSandhi::is_punc(char32_t cp) const {
    return std::find(punc_.begin(), punc_.end(), cp) != punc_.end();
}

bool ToneSandhi::is_reduplication(std::string_view word) {
    const std::vector<char32_t> cps = utf8::to_codepoints(word);
    return cps.size() == 2 && cps[0] == cps[1];
}

bool ToneSandhi::all_tone_three(const std::vector<std::string>& finals) const {
    for (const std::string& f : finals) {
        if (f.empty()) {
            return false;
        }
        if (f.back() != '3') {
            return false;
        }
    }
    return true;
}

std::optional<std::vector<std::string>> ToneSandhi::split_word(std::string_view word) const {
    if (jieba_ == nullptr) {
        return std::nullopt;
    }
    std::vector<std::string> words;
    if (jieba_->cut_for_search(word, &words)) {
        return std::nullopt;
    }
    if (words.empty()) {
        return std::nullopt;
    }
    std::stable_sort(words.begin(), words.end(), [](const std::string& a, const std::string& b) {
        return utf8::length(a) < utf8::length(b);
    });
    const std::string first_subword = words[0];
    const std::vector<char32_t> wcps = utf8::to_codepoints(word);
    const std::vector<char32_t> fcps = utf8::to_codepoints(first_subword);
    std::size_t begin = static_cast<std::size_t>(-1);
    if (fcps.size() <= wcps.size()) {
        for (std::size_t i = 0; i + fcps.size() <= wcps.size(); ++i) {
            bool same = true;
            for (std::size_t k = 0; k < fcps.size(); ++k) {
                if (wcps[i + k] != fcps[k]) {
                    same = false;
                    break;
                }
            }
            if (same) {
                begin = i;
                break;
            }
        }
    }
    std::vector<std::string> out;
    if (begin == 0) {
        out.push_back(first_subword);
        out.push_back(utf8::from_codepoints(std::vector<char32_t>(wcps.begin() + static_cast<std::ptrdiff_t>(fcps.size()),
                                                                  wcps.end())));
    } else {
        std::string second;
        if (fcps.size() < wcps.size()) {
            second = utf8::from_codepoints(
                std::vector<char32_t>(wcps.begin(), wcps.end() - static_cast<std::ptrdiff_t>(fcps.size())));
        }
        out.push_back(std::move(second));
        out.push_back(first_subword);
    }
    return out;
}

// ---------------------------------------------------------------------------
// pre_merge_for_modify
// ---------------------------------------------------------------------------
std::vector<WordPos> ToneSandhi::merge_bu(const std::vector<WordPos>& seg) {
    std::vector<WordPos> new_seg;
    new_seg.reserve(seg.size());
    std::string last_word;
    for (const WordPos& item : seg) {
        std::string word = item.word;
        if (last_word == "不") {
            word = last_word + word;
        }
        if (word != "不") {
            new_seg.push_back(WordPos{word, item.pos});
        }
        last_word = word;
    }
    if (last_word == "不") {
        new_seg.push_back(WordPos{last_word, "d"});
    }
    return new_seg;
}

std::optional<std::vector<WordPos>> ToneSandhi::merge_yi(const std::vector<WordPos>& seg) const {
    std::vector<WordPos> new_seg;
    new_seg.reserve(seg.size());
    std::size_t i = 0;
    while (i < seg.size()) {
        const WordPos& item = seg[i];
        bool merged = false;
        if (i >= 1 && item.word == "一" && i + 1 < seg.size()) {
            if (new_seg.empty()) {
                return std::nullopt;  // Python: new_seg[-1] -> IndexError（被 try/except 吞掉）
            }
            const WordPos& last = new_seg.back();
            if (last.word == seg[i + 1].word && last.pos == "v" && seg[i + 1].pos == "v") {
                new_seg.back().word = last.word + "一" + seg[i + 1].word;
                i += 2;
                merged = true;
            }
        }
        if (!merged) {
            new_seg.push_back(item);
            ++i;
        }
    }
    std::vector<WordPos> out;
    out.reserve(new_seg.size());
    for (const WordPos& item : new_seg) {
        if (!out.empty() && out.back().word == "一") {
            out.back().word += item.word;
        } else {
            out.push_back(item);
        }
    }
    return out;
}

std::vector<WordPos> ToneSandhi::merge_reduplication(const std::vector<WordPos>& seg) {
    std::vector<WordPos> new_seg;
    new_seg.reserve(seg.size());
    for (const WordPos& item : seg) {
        if (!new_seg.empty() && item.word == new_seg.back().word) {
            new_seg.back().word += item.word;
        } else {
            new_seg.push_back(item);
        }
    }
    return new_seg;
}

std::optional<std::vector<WordPos>> ToneSandhi::merge_continuous_three_tones(
    const std::vector<WordPos>& seg) const {
    if (pypinyin_ == nullptr) {
        return std::nullopt;
    }
    std::vector<std::vector<std::string>> sub_finals_list;
    sub_finals_list.reserve(seg.size());
    for (const WordPos& item : seg) {
        std::vector<std::string> finals;
        if (pypinyin_->lazy_finals_tone3(item.word, &finals)) {
            return std::nullopt;
        }
        sub_finals_list.push_back(std::move(finals));
    }
    std::vector<WordPos> new_seg;
    new_seg.reserve(seg.size());
    std::vector<bool> merge_last(seg.size(), false);
    for (std::size_t i = 0; i < seg.size(); ++i) {
        if (i >= 1 && all_tone_three(sub_finals_list[i - 1]) && all_tone_three(sub_finals_list[i]) &&
            !merge_last[i - 1]) {
            const std::string& prev_word = seg[i - 1].word;
            const std::size_t prev_len = utf8::length(prev_word);
            const std::size_t cur_len = utf8::length(seg[i].word);
            if (!is_reduplication(prev_word) && prev_len + cur_len <= 3) {
                if (new_seg.empty()) {
                    return std::nullopt;
                }
                new_seg.back().word = new_seg.back().word + seg[i].word;
                merge_last[i] = true;
            } else {
                new_seg.push_back(seg[i]);
            }
        } else {
            new_seg.push_back(seg[i]);
        }
    }
    return new_seg;
}

std::optional<std::vector<WordPos>> ToneSandhi::merge_continuous_three_tones_2(
    const std::vector<WordPos>& seg) const {
    if (pypinyin_ == nullptr) {
        return std::nullopt;
    }
    std::vector<std::vector<std::string>> sub_finals_list;
    sub_finals_list.reserve(seg.size());
    for (const WordPos& item : seg) {
        std::vector<std::string> finals;
        if (pypinyin_->lazy_finals_tone3(item.word, &finals)) {
            return std::nullopt;
        }
        sub_finals_list.push_back(std::move(finals));
    }
    std::vector<WordPos> new_seg;
    new_seg.reserve(seg.size());
    std::vector<bool> merge_last(seg.size(), false);
    for (std::size_t i = 0; i < seg.size(); ++i) {
        bool take = false;
        if (i >= 1 && !merge_last[i - 1]) {
            const std::vector<std::string>& prev = sub_finals_list[i - 1];
            const std::vector<std::string>& cur = sub_finals_list[i];
            if (prev.empty() || cur.empty() || prev.back().empty() || cur.front().empty()) {
                return std::nullopt;  // Python 侧 IndexError
            }
            if (prev.back().back() == '3' && cur.front().back() == '3') {
                const std::string& prev_word = seg[i - 1].word;
                const std::size_t prev_len = utf8::length(prev_word);
                const std::size_t cur_len = utf8::length(seg[i].word);
                if (!is_reduplication(prev_word) && prev_len + cur_len <= 3) {
                    if (new_seg.empty()) {
                        return std::nullopt;
                    }
                    new_seg.back().word = new_seg.back().word + seg[i].word;
                    merge_last[i] = true;
                    take = true;
                }
            }
        }
        if (!take) {
            new_seg.push_back(seg[i]);
        }
    }
    return new_seg;
}

std::vector<WordPos> ToneSandhi::merge_er(const std::vector<WordPos>& seg) {
    std::vector<WordPos> new_seg;
    new_seg.reserve(seg.size());
    for (std::size_t i = 0; i < seg.size(); ++i) {
        if (i >= 1 && seg[i].word == "儿" && seg[i - 1].word != "#") {
            if (new_seg.empty()) {
                new_seg.push_back(seg[i]);
            } else {
                new_seg.back().word += seg[i].word;
            }
        } else {
            new_seg.push_back(seg[i]);
        }
    }
    return new_seg;
}

std::optional<Error> ToneSandhi::pre_merge_for_modify(std::vector<WordPos>* seg) const {
    if (!ready_) {
        return make_error("zh_tone_sandhi", "ToneSandhi not loaded");
    }
    std::vector<WordPos> cur = std::move(*seg);
    cur = merge_bu(cur);
    if (auto merged = merge_yi(cur)) {
        cur = std::move(*merged);
    }
    cur = merge_reduplication(cur);
    if (auto merged = merge_continuous_three_tones(cur)) {
        cur = std::move(*merged);
    }
    if (auto merged = merge_continuous_three_tones_2(cur)) {
        cur = std::move(*merged);
    }
    cur = merge_er(cur);
    *seg = std::move(cur);
    return std::nullopt;
}

// ---------------------------------------------------------------------------
// modified_tone
// ---------------------------------------------------------------------------
std::optional<Error> ToneSandhi::bu_sandhi(std::string_view word, std::vector<std::string>* finals) const {
    const std::vector<char32_t> cps = utf8::to_codepoints(word);
    if (cps.size() == 3 && cps[1] == U'\u4E0D') {
        return set_tone(finals, 1, '5');
    }
    for (std::size_t i = 0; i < cps.size(); ++i) {
        if (cps[i] == U'\u4E0D' && i + 1 < cps.size() && i + 1 < finals->size() &&
            !(*finals)[i + 1].empty() && (*finals)[i + 1].back() == '4') {
            auto err = set_tone(finals, i, '2');
            if (err) {
                return err;
            }
        }
    }
    return std::nullopt;
}

std::optional<Error> ToneSandhi::yi_sandhi(std::string_view word, std::vector<std::string>* finals) const {
    const std::vector<char32_t> cps = utf8::to_codepoints(word);
    const std::size_t yi_pos = cp_index_of(word, U'\u4E00');
    if (yi_pos != static_cast<std::size_t>(-1)) {
        bool all_numeric = true;
        for (const char32_t cp : cps) {
            if (cp != U'\u4E00' && !is_py_numeric(cp)) {
                all_numeric = false;
                break;
            }
        }
        if (all_numeric) {
            return std::nullopt;
        }
    }
    if (cps.size() == 3 && cps[1] == U'\u4E00' && cps[0] == cps[2]) {
        return set_tone(finals, 1, '5');
    }
    if (starts_with_cps(word, "第一")) {
        return set_tone(finals, 1, '1');
    }
    for (std::size_t i = 0; i < cps.size(); ++i) {
        if (cps[i] != U'\u4E00' || i + 1 >= cps.size()) {
            continue;
        }
        if (i + 1 < finals->size() && !(*finals)[i + 1].empty() && (*finals)[i + 1].back() == '4') {
            auto err = set_tone(finals, i, '2');
            if (err) {
                return err;
            }
        } else if (!is_punc(cps[i + 1])) {
            auto err = set_tone(finals, i, '4');
            if (err) {
                return err;
            }
        }
    }
    return std::nullopt;
}

std::optional<Error> ToneSandhi::neural_sandhi(std::string_view word, std::string_view pos,
                                               std::vector<std::string>* finals) const {
    const std::vector<char32_t> cps = utf8::to_codepoints(word);
    const std::size_t n = cps.size();
    if (n == 0) {
        return std::nullopt;
    }
    const bool pos_starts_na = !pos.empty() && (pos[0] == 'n' || pos[0] == 'v' || pos[0] == 'a');
    const bool not_must_not = must_not_neural_.find(std::string(word)) == must_not_neural_.end();
    for (std::size_t j = 0; j < n; ++j) {
        if (j >= 1 && cps[j] == cps[j - 1] && pos_starts_na && not_must_not) {
            auto err = set_tone(finals, j, '5');
            if (err) {
                return err;
            }
        }
    }
    const std::size_t ge_idx = cp_index_of(word, U'\u4E2A');
    const bool ge_rule =
        (ge_idx != static_cast<std::size_t>(-1) && ge_idx >= 1 &&
         (is_py_numeric(cps[ge_idx - 1]) ||
          in_charset(cps[ge_idx - 1], U"\u51E0\u6709\u4E24\u534A\u591A\u5404\u6574\u6BCF\u505A\u662F"))) ||
        word == "个";
    auto apply_tone = [&](std::size_t index, char tone) -> std::optional<Error> {
        return set_tone(finals, index, tone);
    };
    if (n >= 1 && is_delim(cps[n - 1])) {
        if (auto err = apply_tone(n - 1, '5')) {
            return err;
        }
    } else if (n >= 1 && in_charset(cps[n - 1], U"\u7684\u5730\u5F97")) {
        if (auto err = apply_tone(n - 1, '5')) {
            return err;
        }
    } else if (n == 1 && in_charset(cps[0], U"\u4E86\u7740\u8FC7") &&
               (pos == "ul" || pos == "uz" || pos == "ug")) {
        if (auto err = apply_tone(n - 1, '5')) {
            return err;
        }
    } else if (n > 1 && in_charset(cps[n - 1], U"\u4EEC\u5B50") && (pos == "r" || pos == "n") &&
               not_must_not) {
        if (auto err = apply_tone(n - 1, '5')) {
            return err;
        }
    } else if (n > 1 && in_charset(cps[n - 1], U"\u4E0A\u4E0B\u91CC") &&
               (pos == "s" || pos == "l" || pos == "f")) {
        if (auto err = apply_tone(n - 1, '5')) {
            return err;
        }
    } else if (n > 1 && in_charset(cps[n - 1], U"\u6765\u53BB") &&
               in_charset(cps[n - 2], U"\u4E0A\u4E0B\u8FDB\u51FA\u56DE\u8FC7\u8D77\u5F00")) {
        if (auto err = apply_tone(n - 1, '5')) {
            return err;
        }
    } else if (ge_rule) {
        if (ge_idx == static_cast<std::size_t>(-1)) {
            return make_error("zh_tone_sandhi", "ge_idx missing for word=个");
        }
        if (auto err = apply_tone(ge_idx, '5')) {
            return err;
        }
    } else {
        if (word_or_last2_in_must_neural(word)) {
            if (auto err = apply_tone(n - 1, '5')) {
                return err;
            }
        }
    }
    auto word_list = split_word(word);
    if (!word_list) {
        return make_error("zh_tone_sandhi", "split_word failed", std::string(word));
    }
    const std::size_t len0 = utf8::length((*word_list)[0]);
    std::vector<std::string> f0(finals->begin(), finals->begin() + static_cast<std::ptrdiff_t>(std::min(len0, finals->size())));
    std::vector<std::string> f1;
    if (len0 < finals->size()) {
        f1.assign(finals->begin() + static_cast<std::ptrdiff_t>(len0), finals->end());
    }
    std::vector<std::string>* lists[2] = {&f0, &f1};
    for (std::size_t i = 0; i < 2; ++i) {
        if (word_or_last2_in_must_neural((*word_list)[i])) {
            if (lists[i]->empty()) {
                return make_error("zh_tone_sandhi", "empty sub finals");
            }
            auto err = set_tone(lists[i], lists[i]->size() - 1, '5');
            if (err) {
                return err;
            }
        }
    }
    finals->clear();
    finals->insert(finals->end(), f0.begin(), f0.end());
    finals->insert(finals->end(), f1.begin(), f1.end());
    return std::nullopt;
}

std::optional<Error> ToneSandhi::three_sandhi(std::string_view word, std::vector<std::string>* finals) const {
    const std::size_t n = utf8::length(word);
    if (n == 2 && all_tone_three(*finals)) {
        return set_tone(finals, 0, '2');
    }
    if (n == 3) {
        auto word_list = split_word(word);
        if (!word_list) {
            return make_error("zh_tone_sandhi", "split_word failed", std::string(word));
        }
        const std::size_t len0 = utf8::length((*word_list)[0]);
        if (all_tone_three(*finals)) {
            if (len0 == 2) {
                auto err = set_tone(finals, 0, '2');
                if (err) {
                    return err;
                }
                return set_tone(finals, 1, '2');
            }
            if (len0 == 1) {
                return set_tone(finals, 1, '2');
            }
        } else {
            std::vector<std::string> f0(finals->begin(),
                                        finals->begin() + static_cast<std::ptrdiff_t>(std::min(len0, finals->size())));
            std::vector<std::string> f1;
            if (len0 < finals->size()) {
                f1.assign(finals->begin() + static_cast<std::ptrdiff_t>(len0), finals->end());
            }
            std::vector<std::string>* lists[2] = {&f0, &f1};
            for (std::size_t i = 0; i < 2; ++i) {
                std::vector<std::string>& sub = *lists[i];
                if (all_tone_three(sub) && sub.size() == 2) {
                    auto err = set_tone(&sub, 0, '2');
                    if (err) {
                        return err;
                    }
                } else if (i == 1 && !all_tone_three(sub) && !sub.empty() && !sub[0].empty() &&
                           sub[0].back() == '3' && !f0.empty() && !f0.back().empty() && f0.back().back() == '3') {
                    auto err = set_tone(&f0, f0.size() - 1, '2');
                    if (err) {
                        return err;
                    }
                }
                finals->clear();
                finals->insert(finals->end(), f0.begin(), f0.end());
                finals->insert(finals->end(), f1.begin(), f1.end());
            }
        }
        return std::nullopt;
    }
    if (n == 4) {
        std::vector<std::string> f0(finals->begin(),
                                    finals->begin() + static_cast<std::ptrdiff_t>(std::min<std::size_t>(2, finals->size())));
        std::vector<std::string> f1;
        if (finals->size() > 2) {
            f1.assign(finals->begin() + 2, finals->end());
        }
        finals->clear();
        for (std::vector<std::string>* sub : {&f0, &f1}) {
            if (all_tone_three(*sub)) {
                auto err = set_tone(sub, 0, '2');
                if (err) {
                    return err;
                }
            }
            finals->insert(finals->end(), sub->begin(), sub->end());
        }
    }
    return std::nullopt;
}

std::optional<Error> ToneSandhi::modified_tone(std::string_view word, std::string_view pos,
                                               std::vector<std::string>* finals) const {
    if (!ready_) {
        return make_error("zh_tone_sandhi", "ToneSandhi not loaded");
    }
    if (auto err = bu_sandhi(word, finals)) {
        return err;
    }
    if (auto err = yi_sandhi(word, finals)) {
        return err;
    }
    if (auto err = neural_sandhi(word, pos, finals)) {
        return err;
    }
    return three_sandhi(word, finals);
}

}  // namespace gsv::frontend::zh
} // extern "C++"
