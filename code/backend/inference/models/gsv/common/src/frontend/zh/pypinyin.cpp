module;
// ============================================================================
// src/frontend/zh/pypinyin.cpp —— pypinyin 0.55.0 等价实现
// ============================================================================

#include <cstring>

module gsv.frontend;
import std;
import gsv.frontend.utf8;
import gsv.frontend.zh;

extern "C++" {
namespace gsv::frontend::zh {
namespace {

// pypinyin.constants.RE_HANS 的字符类（SUPPORT_UCS4=True 分支，逐区间照抄）。
struct Range {
    char32_t lo;
    char32_t hi;
};
constexpr std::array<Range, 19> kHanRanges = {{
    {0x3007, 0x3007}, {0xE815, 0xE864}, {0xFA18, 0xFA18}, {0x3400, 0x4DBF},
    {0x4E00, 0x9FFF}, {0xF900, 0xFAFF}, {0x20000, 0x2A6DF}, {0x2A703, 0x2B73F},
    {0x2B740, 0x2B81D}, {0x2B825, 0x2BF6E}, {0x2C029, 0x2CE93}, {0x2D016, 0x2D016},
    {0x2D11B, 0x2EBD9}, {0x2F80A, 0x2FA1F}, {0x30000, 0x3134A}, {0x300F7, 0x31288},
    {0x30EDD, 0x30EDD}, {0x30EDE, 0x30EDE}, {0x31350, 0x32389},
}};

// pypinyin.style._constants._INITIALS（strict=True）
constexpr std::array<std::string_view, 21> kInitials = {
    "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h", "j",
    "q", "x", "zh", "ch", "sh", "r", "z", "c", "s",
};
// _INITIALS_NOT_STRICT = _INITIALS + ['y', 'w']（顺序：先 strict 表，再 y,w）
constexpr std::array<std::string_view, 23> kInitialsNotStrict = {
    "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h", "j",
    "q", "x", "zh", "ch", "sh", "r", "z", "c", "s", "y", "w",
};

// pypinyin.style._constants._FINALS（顺序不影响 contains 判断）
const std::array<std::u32string, 39>& finals_table() {
    static const std::array<std::u32string, 39> kFinals = {
        U"i",   U"u",    U"\u00FC", U"a",   U"ia",  U"ua",  U"o",   U"uo",  U"e",
        U"ie",  U"\u00FCe", U"ai", U"uai", U"ei",  U"uei", U"ao",  U"iao", U"ou",
        U"iou", U"an",   U"ian", U"uan", U"\u00FCan", U"en", U"in", U"uen", U"\u00FCn",
        U"ang", U"iang", U"uang", U"eng", U"ing", U"ueng", U"ong", U"iong",
        U"er",  U"\u00EA",
    };
    return kFinals;
}

bool in_finals(const std::u32string& s) {
    const auto& table = finals_table();
    for (const auto& f : table) {
        if (f == s) {
            return true;
        }
    }
    return false;
}

std::size_t initial_prefix_len(const std::u32string& s, bool strict) {
    if (strict) {
        for (const std::string_view init : kInitials) {
            if (s.size() >= init.size() &&
                std::equal(init.begin(), init.end(), s.begin(),
                           [](char a, char32_t b) { return static_cast<char32_t>(static_cast<unsigned char>(a)) == b; })) {
                return init.size();
            }
        }
        return 0;
    }
    for (const std::string_view init : kInitialsNotStrict) {
        if (s.size() >= init.size() &&
            std::equal(init.begin(), init.end(), s.begin(),
                       [](char a, char32_t b) { return static_cast<char32_t>(static_cast<unsigned char>(a)) == b; })) {
            return init.size();
        }
    }
    return 0;
}

// pypinyin.standard.convert_zero_consonant（toneless 版：UV_MAP/I_TONES/U_TONES 里只剩 u/i）
std::u32string convert_zero_consonant(const std::u32string& pinyin) {
    const std::u32string raw = pinyin;
    std::u32string p = pinyin;
    if (!p.empty() && p[0] == U'y') {
        const std::u32string no_y = p.substr(1);
        const char32_t first = no_y.empty() ? 0 : no_y[0];
        if (first == U'u') {
            p = U"\u00FC" + p.substr(2);
        } else if (first == U'i') {
            p = no_y;
        } else {
            p = U"i" + no_y;
        }
    }
    if (!raw.empty() && raw[0] == U'w') {
        const std::u32string no_w = p.substr(1);
        const char32_t first = no_w.empty() ? 0 : no_w[0];
        if (first == U'u') {
            p = p.substr(1);
        } else {
            p = U"u" + p.substr(1);
        }
    }
    if (!in_finals(p)) {
        return raw;
    }
    return p;
}

// ^(j|q|x)(u)(.*)$ -> j/q/x + ü + rest
std::u32string convert_uv(const std::u32string& pinyin) {
    if (pinyin.size() >= 2 && (pinyin[0] == U'j' || pinyin[0] == U'q' || pinyin[0] == U'x') && pinyin[1] == U'u') {
        return pinyin.substr(0, 1) + U"\u00FC" + pinyin.substr(2);
    }
    return pinyin;
}

bool is_ascii_lower_letter(char32_t cp) { return cp >= U'a' && cp <= U'z'; }

// ([a-z]+)(suffix)$ -> prefix + replacement（仅后缀，toneless）
bool replace_final_suffix(std::u32string* pinyin, std::string_view suffix, std::u32string_view replacement) {
    const std::size_t n = pinyin->size();
    if (suffix.empty() || n < suffix.size() + 1) {
        return false;
    }
    for (std::size_t i = 0; i < suffix.size(); ++i) {
        if ((*pinyin)[n - suffix.size() + i] != static_cast<char32_t>(static_cast<unsigned char>(suffix[i]))) {
            return false;
        }
    }
    for (std::size_t i = 0; i + suffix.size() < n; ++i) {
        if (!is_ascii_lower_letter((*pinyin)[i])) {
            return false;
        }
    }
    *pinyin = pinyin->substr(0, n - suffix.size()) + std::u32string(replacement);
    return true;
}

// pypinyin.standard.convert_finals（toneless 输入）
std::u32string convert_finals(const std::u32string& pinyin) {
    std::u32string p = convert_zero_consonant(pinyin);
    p = convert_uv(p);
    replace_final_suffix(&p, "iu", U"iou");
    replace_final_suffix(&p, "ui", U"uei");
    replace_final_suffix(&p, "un", U"uen");
    return p;
}

std::u32string utf8_to_u32(std::string_view s) {
    const std::vector<char32_t> cps = utf8::to_codepoints(s);
    return std::u32string(cps.begin(), cps.end());
}

std::string u32_to_utf8(const std::u32string& s) {
    std::vector<char32_t> cps(s.begin(), s.end());
    return utf8::from_codepoints(cps);
}

// 去掉所有 ASCII 数字；把 'v' 换成 ü（模拟 replace_symbol_to_no_symbol + replace('v','ü')）
std::u32string strip_digits_and_v(std::string_view pinyin) {
    std::u32string out;
    out.reserve(pinyin.size());
    for (const char32_t cp : utf8::to_codepoints(pinyin)) {
        if (cp >= U'0' && cp <= U'9') {
            continue;
        }
        if (cp == U'v') {
            out.push_back(0x00FC);
        } else {
            out.push_back(cp);
        }
    }
    return out;
}

// Python 字符串的“整串前缀”判断：pinyin.startswith(init)
bool starts_with_ascii(std::string_view pinyin, std::string_view init) {
    return pinyin.size() >= init.size() && pinyin.substr(0, init.size()) == init;
}

}  // namespace

bool is_han(char32_t cp) noexcept {
    for (const Range& r : kHanRanges) {
        if (cp >= r.lo && cp <= r.hi) {
            return true;
        }
    }
    return false;
}

bool is_han_run(const char32_t* cps, std::size_t n) noexcept {
    if (n == 0) {
        return false;
    }
    for (std::size_t i = 0; i < n; ++i) {
        if (!is_han(cps[i])) {
            return false;
        }
    }
    return true;
}

std::string cps_to_string(const char32_t* cps, std::size_t n) {
    std::vector<char32_t> tmp(cps, cps + n);
    return utf8::from_codepoints(tmp);
}

int compare_cps(std::string_view a, std::string_view b) noexcept {
    const std::vector<char32_t> ca = utf8::to_codepoints(a);
    const std::vector<char32_t> cb = utf8::to_codepoints(b);
    const std::size_t n = std::min(ca.size(), cb.size());
    for (std::size_t i = 0; i < n; ++i) {
        if (ca[i] != cb[i]) {
            return ca[i] < cb[i] ? -1 : 1;
        }
    }
    if (ca.size() == cb.size()) {
        return 0;
    }
    return ca.size() < cb.size() ? -1 : 1;
}

std::string slice_cps(const std::vector<char32_t>& cps, std::size_t begin, std::size_t end) {
    if (begin >= cps.size()) {
        return {};
    }
    end = std::min(end, cps.size());
    return cps_to_string(cps.data() + begin, end - begin);
}

// ---------------------------------------------------------------------------
// to_initials / to_finals_tone3
// ---------------------------------------------------------------------------
std::string to_initials_tone3(std::string_view pinyin) {
    for (const std::string_view init : kInitials) {
        if (starts_with_ascii(pinyin, init)) {
            return std::string(init);
        }
    }
    return {};
}

std::string to_finals_tone3(std::string_view pinyin_in) {
    // pinyin.replace('5', '')
    std::string pinyin;
    pinyin.reserve(pinyin_in.size());
    for (const char ch : pinyin_in) {
        if (ch != '5') {
            pinyin.push_back(ch);
        }
    }
    // to_finals(pinyin, strict=True, v_to_u=False)
    const std::u32string no_symbol = strip_digits_and_v(pinyin);
    std::u32string converted = convert_finals(no_symbol);
    std::size_t init_len = initial_prefix_len(converted, /*strict=*/true);
    std::u32string finals = converted.substr(init_len);
    if (!in_finals(finals)) {
        const std::size_t init_len2 = initial_prefix_len(converted, /*strict=*/false);
        finals = converted.substr(init_len2);
        if (!in_finals(finals)) {
            return {};
        }
    }
    if (finals.empty()) {
        return {};
    }
    std::string finals_utf8 = u32_to_utf8(finals);
    // _fix_v_u(..., v_to_u=False): ü -> v
    {
        std::vector<char32_t> cps = utf8::to_codepoints(finals_utf8);
        for (char32_t& cp : cps) {
            if (cp == 0x00FC) {
                cp = U'v';
            }
        }
        finals_utf8 = utf8::from_codepoints(cps);
    }
    // numbers = findall(\d, replace_symbol_to_number(pinyin))  —— 输入是 ASCII TONE3，直接找数字
    char number = 0;
    for (const char ch : pinyin) {
        if (ch >= '0' && ch <= '9') {
            number = ch;
            break;
        }
    }
    // neutral_tone_with_five=True：没有声调数字时补 '5'
    finals_utf8.push_back(number == 0 ? '5' : number);
    return finals_utf8;
}

// ---------------------------------------------------------------------------
// Pypinyin
// ---------------------------------------------------------------------------
std::optional<Error> Pypinyin::load(const std::filesystem::path& data_dir, Pypinyin* out) {
    out->ready_ = false;
    data::GsvfFile file;
    if (auto err = data::GsvfFile::open(data_dir / "pypinyin.bin", &file)) {
        return err;
    }
    if (file.kind() != 2) {
        return make_error("zh_pypinyin_data", "pypinyin.bin kind != 2");
    }
    out->file_ = std::move(file);

    out->raw_ = out->file_.string_pool("raw");
    out->tone3_ = out->file_.string_pool("tone3");
    out->initials_ = out->file_.string_pool("initials");
    out->finals_ = out->file_.string_pool("finals");
    if (out->raw_.empty() || out->raw_.size() != out->tone3_.size() ||
        out->raw_.size() != out->initials_.size() || out->raw_.size() != out->finals_.size()) {
        return make_error("zh_pypinyin_data", "pypinyin string pools size mismatch");
    }
    out->char_cp_ = out->file_.u32_span(out->file_.section("char_cp"));
    out->char_first_ = out->file_.u32_span(out->file_.section("char_first"));
    if (out->char_cp_.size() != out->char_first_.size() || out->char_cp_.empty()) {
        return make_error("zh_pypinyin_data", "pypinyin char arrays size mismatch");
    }
    out->phrase_cp_off_ = out->file_.u32_span(out->file_.section("phrase_cp_off"));
    out->phrase_cps_ = out->file_.u32_span(out->file_.section("phrase_cps"));
    out->phrase_id_off_ = out->file_.u32_span(out->file_.section("phrase_id_off"));
    out->phrase_ids_ = out->file_.u32_span(out->file_.section("phrase_ids"));
    const std::size_t n_phrase = out->file_.string_pool("phrase").size();
    if (n_phrase == 0 || out->phrase_cp_off_.size() != n_phrase + 1 ||
        out->phrase_id_off_.size() != n_phrase + 1 || out->phrase_cps_.size() != out->phrase_ids_.size()) {
        return make_error("zh_pypinyin_data", "pypinyin phrase arrays size mismatch");
    }
    out->phrase_count_ = n_phrase;
    // char_cp 必须升序（二分查找前提）
    for (std::size_t i = 1; i < out->char_cp_.size(); ++i) {
        if (out->char_cp_[i - 1] >= out->char_cp_[i]) {
            return make_error("zh_pypinyin_data", "pypinyin char_cp not sorted");
        }
    }
    out->ready_ = true;
    return std::nullopt;
}

int Pypinyin::find_char_index(char32_t cp) const noexcept {
    std::size_t lo = 0;
    std::size_t hi = char_cp_.size();
    while (lo < hi) {
        const std::size_t mid = lo + (hi - lo) / 2;
        if (char_cp_[mid] < static_cast<std::uint32_t>(cp)) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if (lo < char_cp_.size() && char_cp_[lo] == static_cast<std::uint32_t>(cp)) {
        return static_cast<int>(lo);
    }
    return -1;
}

bool Pypinyin::narrow_phrase_range(const char32_t* cps, std::size_t depth, std::size_t* lo,
                                   std::size_t* hi) const {
    auto cmp = [&](std::size_t idx) -> int {
        const std::size_t len = phrase_len(idx);
        if (len <= depth) {
            return -1;  // 该短语是查询前缀的“短前缀”，按字典序排在前面
        }
        const std::uint32_t c = phrase_cps_[phrase_cp_off_[idx] + depth];
        const std::uint32_t target = static_cast<std::uint32_t>(cps[depth]);
        if (c < target) {
            return -1;
        }
        if (c > target) {
            return 1;
        }
        return 0;
    };
    const std::size_t begin = *lo;
    const std::size_t end = *hi;
    // lower_bound: 第一个 cmp >= 0
    std::size_t a = begin;
    std::size_t b = end;
    while (a < b) {
        const std::size_t mid = a + (b - a) / 2;
        if (cmp(mid) < 0) {
            a = mid + 1;
        } else {
            b = mid;
        }
    }
    const std::size_t first = a;
    // upper_bound: 第一个 cmp > 0
    std::size_t c = first;
    std::size_t d = end;
    while (c < d) {
        const std::size_t mid = c + (d - c) / 2;
        if (cmp(mid) <= 0) {
            c = mid + 1;
        } else {
            d = mid;
        }
    }
    const std::size_t last = c;
    if (first >= last) {
        return false;
    }
    *lo = first;
    *hi = last;
    return true;
}

int Pypinyin::find_phrase(const char32_t* cps, std::size_t n) const noexcept {
    std::size_t lo = 0;
    std::size_t hi = phrase_count_;
    for (std::size_t depth = 0; depth < n; ++depth) {
        if (!narrow_phrase_range(cps, depth, &lo, &hi)) {
            return -1;
        }
    }
    if (lo < hi && phrase_len(lo) == n) {
        return static_cast<int>(lo);
    }
    return -1;
}

void Pypinyin::mmseg_cut(const char32_t* cps, std::size_t n,
                         std::vector<std::pair<std::size_t, std::size_t>>* out) const {
    // pypinyin.seg.mmseg.Seg.cut 的逐行复刻（no_non_phrases=True）。
    std::size_t remain = 0;
    while (remain < n) {
        std::size_t matched_len = 0;
        std::size_t last_valid_len = 0;
        bool broke = false;
        std::size_t lo = 0;
        std::size_t hi = phrase_count_;
        for (std::size_t index = remain; index < n; ++index) {
            const std::size_t depth = index - remain;
            if (!narrow_phrase_range(cps + remain, depth, &lo, &hi)) {
                broke = true;
                break;
            }
            matched_len = depth + 1;
            if (phrase_len(lo) == matched_len) {  // word in PHRASES_DICT
                last_valid_len = matched_len;
            }
        }
        (void)matched_len;
        if (broke) {
            if (last_valid_len != 0) {
                out->emplace_back(remain, last_valid_len);
                remain += last_valid_len;
            } else {
                out->emplace_back(remain, 1);
                remain += 1;
            }
        } else {
            if (last_valid_len != 0) {
                out->emplace_back(remain, last_valid_len);
                remain += last_valid_len;
            } else {
                // no_non_phrases=True 且 remain 不在 PHRASES_DICT：逐字输出
                for (std::size_t i = remain; i < n; ++i) {
                    out->emplace_back(i, 1);
                }
                remain = n;
            }
        }
    }
}

void Pypinyin::append_single_reading(char32_t cp, Style style, std::vector<std::string>* out) const {
    const int idx = find_char_index(cp);
    if (idx < 0) {
        // PINYIN_DICT 缺字：handle_nopinyin(errors='default') 返回字符本身，
        // 再按风格转换；INITIALS / FINALS_TONE3 的结果都是空串，TONE3 是字符本身。
        switch (style) {
            case Style::tone3:
                out->push_back(encode_cp(cp));
                break;
            default:
                out->push_back(std::string());
                break;
        }
        return;
    }
    const std::uint32_t id = char_first_[static_cast<std::size_t>(idx)];
    switch (style) {
        case Style::tone3:
            out->emplace_back(tone3_[id]);
            break;
        case Style::initials:
            out->emplace_back(initials_[id]);
            break;
        case Style::finals_tone3:
            out->emplace_back(finals_[id]);
            break;
    }
}

void Pypinyin::append_word_readings(const char32_t* cps, std::size_t n, Style style,
                                    std::vector<std::string>* out) const {
    const int phrase = find_phrase(cps, n);
    if (phrase >= 0) {
        const std::size_t base = phrase_id_off_[static_cast<std::size_t>(phrase)];
        for (std::size_t k = 0; k < n; ++k) {
            const std::uint32_t id = phrase_ids_[base + k];
            switch (style) {
                case Style::tone3:
                    out->emplace_back(tone3_[id]);
                    break;
                case Style::initials:
                    out->emplace_back(initials_[id]);
                    break;
                case Style::finals_tone3:
                    out->emplace_back(finals_[id]);
                    break;
            }
        }
        return;
    }
    for (std::size_t k = 0; k < n; ++k) {
        append_single_reading(cps[k], style, out);
    }
}

void Pypinyin::append_mmseg_words(const char32_t* cps, std::size_t n, Style style,
                                  std::vector<std::string>* out) const {
    std::vector<std::pair<std::size_t, std::size_t>> words;
    words.reserve(n);
    mmseg_cut(cps, n, &words);
    for (const auto& [begin, len] : words) {
        append_word_readings(cps + begin, len, style, out);
    }
}

std::optional<Error> Pypinyin::sentence_tone3(std::string_view text, std::vector<std::string>* out) const {
    if (!ready_) {
        return make_error("zh_pypinyin", "Pypinyin not loaded");
    }
    out->clear();
    if (text.empty()) {
        return std::nullopt;
    }
    const std::vector<char32_t> cps = to_cps(text);
    std::size_t i = 0;
    while (i < cps.size()) {
        const bool han = is_han(cps[i]);
        std::size_t j = i + 1;
        while (j < cps.size() && is_han(cps[j]) == han) {
            ++j;
        }
        if (han) {
            append_mmseg_words(cps.data() + i, j - i, Style::tone3, out);
        } else {
            out->push_back(slice_cps(cps, i, j));
        }
        i = j;
    }
    return std::nullopt;
}

std::optional<Error> Pypinyin::lazy_initials(std::string_view word, std::vector<std::string>* out) const {
    if (!ready_) {
        return make_error("zh_pypinyin", "Pypinyin not loaded");
    }
    out->clear();
    if (word.empty()) {
        return std::nullopt;
    }
    const std::vector<char32_t> cps = to_cps(word);
    std::size_t i = 0;
    while (i < cps.size()) {
        const bool han = is_han(cps[i]);
        std::size_t j = i + 1;
        while (j < cps.size() && is_han(cps[j]) == han) {
            ++j;
        }
        if (han) {
            append_mmseg_words(cps.data() + i, j - i, Style::initials, out);
        } else {
            out->push_back(slice_cps(cps, i, j));
        }
        i = j;
    }
    return std::nullopt;
}

std::optional<Error> Pypinyin::lazy_finals_tone3(std::string_view word, std::vector<std::string>* out) const {
    if (!ready_) {
        return make_error("zh_pypinyin", "Pypinyin not loaded");
    }
    out->clear();
    if (word.empty()) {
        return std::nullopt;
    }
    const std::vector<char32_t> cps = to_cps(word);
    std::size_t i = 0;
    while (i < cps.size()) {
        const bool han = is_han(cps[i]);
        std::size_t j = i + 1;
        while (j < cps.size() && is_han(cps[j]) == han) {
            ++j;
        }
        if (han) {
            append_mmseg_words(cps.data() + i, j - i, Style::finals_tone3, out);
        } else {
            out->push_back(slice_cps(cps, i, j));
        }
        i = j;
    }
    return std::nullopt;
}

std::optional<Error> Pypinyin::seg_phrases(std::string_view han_run, std::vector<std::string>* out) const {
    if (!ready_) {
        return make_error("zh_pypinyin", "Pypinyin not loaded");
    }
    out->clear();
    const std::vector<char32_t> cps = to_cps(han_run);
    std::size_t i = 0;
    while (i < cps.size()) {
        const bool han = is_han(cps[i]);
        std::size_t j = i + 1;
        while (j < cps.size() && is_han(cps[j]) == han) {
            ++j;
        }
        if (han) {
            std::vector<std::pair<std::size_t, std::size_t>> words;
            mmseg_cut(cps.data() + i, j - i, &words);
            for (const auto& [begin, len] : words) {
                out->push_back(cps_to_string(cps.data() + i + begin, len));
            }
        } else {
            out->push_back(slice_cps(cps, i, j));
        }
        i = j;
    }
    return std::nullopt;
}

bool Pypinyin::char_reading(char32_t cp, std::string_view* tone3, std::string_view* initials,
                            std::string_view* finals) const {
    const int idx = find_char_index(cp);
    if (idx < 0) {
        return false;
    }
    const std::uint32_t id = char_first_[static_cast<std::size_t>(idx)];
    if (tone3 != nullptr) {
        *tone3 = tone3_[id];
    }
    if (initials != nullptr) {
        *initials = initials_[id];
    }
    if (finals != nullptr) {
        *finals = finals_[id];
    }
    return true;
}

}  // namespace gsv::frontend::zh
} // extern "C++"
