// ============================================================================
// src/frontend/zh/jieba.cpp —— jieba-fast 0.53 等价实现
// ============================================================================
#include "frontend/zh/jieba.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <bitset>
#include <limits>
#include <unordered_map>

#include "frontend/utf8.hpp"

namespace gsv::frontend::zh {
namespace {

// Python 的 \s（jieba 的 re_skip 用）；前端文本域覆盖 ASCII 空白 + 常见 Unicode 空白。
bool is_space_cp(char32_t cp) {
    switch (cp) {
        case 0x09: case 0x0A: case 0x0B: case 0x0C: case 0x0D: case 0x20:
        case 0x85: case 0xA0: case 0x1680: case 0x2028: case 0x2029:
        case 0x202F: case 0x205F: case 0x3000: case 0xFEFF:
            return true;
        default:
            return cp >= 0x2000 && cp <= 0x200A;
    }
}

bool in_4e00_9fd5(char32_t cp) { return cp >= 0x4E00 && cp <= 0x9FD5; }
bool is_ascii_alpha_local(char32_t cp) { return (cp >= U'a' && cp <= U'z') || (cp >= U'A' && cp <= U'Z'); }
bool is_ascii_digit_local(char32_t cp) { return cp >= U'0' && cp <= U'9'; }
bool is_ascii_alnum_local(char32_t cp) { return is_ascii_alpha_local(cp) || is_ascii_digit_local(cp); }

// re_han_default = ([\u4E00-\u9FD5a-zA-Z0-9+#&\\._%]+)
bool in_han_default(char32_t cp) {
    if (in_4e00_9fd5(cp) || is_ascii_alnum_local(cp)) {
        return true;
    }
    switch (cp) {
        case U'+': case U'#': case U'&': case U'.': case U'_': case U'%':
            return true;
        default:
            return false;
    }
}

// re_han_internal = ([\u4E00-\u9FD5a-zA-Z0-9+#&\\._]+)
bool in_han_internal(char32_t cp) {
    if (in_4e00_9fd5(cp) || is_ascii_alnum_local(cp)) {
        return true;
    }
    switch (cp) {
        case U'+': case U'#': case U'&': case U'.': case U'_':
            return true;
        default:
            return false;
    }
}

struct Piece {
    std::size_t begin = 0;
    std::size_t len = 0;
    bool is_match = false;
};

// Python re.split(pattern_with_one_group, text) 的等价：返回 [未匹配段, 匹配段, 未匹配段, ...]。
template <typename MatchFn>
std::vector<Piece> split_keep(const char32_t* cps, std::size_t n, MatchFn match_at) {
    std::vector<Piece> out;
    std::vector<std::pair<std::size_t, std::size_t>> matches;
    std::size_t i = 0;
    while (i < n) {
        const std::size_t len = match_at(cps + i, n - i);
        if (len > 0) {
            matches.emplace_back(i, len);
            i += len;
        } else {
            ++i;
        }
    }
    std::size_t pos = 0;
    for (const auto& [start, len] : matches) {
        out.push_back(Piece{pos, start - pos, false});
        out.push_back(Piece{start, len, true});
        pos = start + len;
    }
    out.push_back(Piece{pos, n - pos, false});
    return out;
}

std::size_t match_han_default(const char32_t* cps, std::size_t n) {
    std::size_t i = 0;
    while (i < n && in_han_default(cps[i])) {
        ++i;
    }
    return i;
}

std::size_t match_han_internal(const char32_t* cps, std::size_t n) {
    std::size_t i = 0;
    while (i < n && in_han_internal(cps[i])) {
        ++i;
    }
    return i;
}

std::size_t match_han_detail(const char32_t* cps, std::size_t n) {
    std::size_t i = 0;
    while (i < n && in_4e00_9fd5(cps[i])) {
        ++i;
    }
    return i;
}

// (\r\n|\s)
std::size_t match_skip(const char32_t* cps, std::size_t n) {
    if (n >= 2 && cps[0] == U'\r' && cps[1] == U'\n') {
        return 2;
    }
    if (n >= 1 && is_space_cp(cps[0])) {
        return 1;
    }
    return 0;
}

// finalseg re_skip = ([a-zA-Z0-9]+(?:\.\d+)?%?)
std::size_t match_finalseg_skip(const char32_t* cps, std::size_t n) {
    std::size_t i = 0;
    while (i < n && is_ascii_alnum_local(cps[i])) {
        ++i;
    }
    if (i == 0) {
        return 0;
    }
    if (i + 1 < n && cps[i] == U'.' && is_ascii_digit_local(cps[i + 1])) {
        ++i;
        while (i < n && is_ascii_digit_local(cps[i])) {
            ++i;
        }
    }
    if (i < n && cps[i] == U'%') {
        ++i;
    }
    return i;
}

// posseg re_skip_detail = ([\.0-9]+|[a-zA-Z0-9]+)
std::size_t match_skip_detail(const char32_t* cps, std::size_t n) {
    if (n == 0) {
        return 0;
    }
    if (cps[0] == U'.' || is_ascii_digit_local(cps[0])) {
        std::size_t i = 0;
        while (i < n && (cps[i] == U'.' || is_ascii_digit_local(cps[i]))) {
            ++i;
        }
        return i;
    }
    if (is_ascii_alnum_local(cps[0])) {
        std::size_t i = 0;
        while (i < n && is_ascii_alnum_local(cps[i])) {
            ++i;
        }
        return i;
    }
    return 0;
}

std::vector<double> read_f64(const data::GsvfFile& file, std::string_view name) {
    const std::span<const std::uint8_t> bytes = file.section(name);
    std::vector<double> out(bytes.size() / sizeof(double));
    if (!out.empty()) {
        std::memcpy(out.data(), bytes.data(), out.size() * sizeof(double));
    }
    return out;
}

constexpr double kMinInf = -std::numeric_limits<double>::infinity();

}  // namespace

// ---------------------------------------------------------------------------
// 加载
// ---------------------------------------------------------------------------
std::optional<Error> Jieba::load(const std::filesystem::path& data_dir, Jieba* out) {
    out->ready_ = false;
    {
        data::GsvfFile file;
        if (auto err = data::GsvfFile::open(data_dir / "jieba" / "dict.bin", &file)) {
            return err;
        }
        if (file.kind() != 7) {
            return make_error("zh_jieba_data", "jieba/dict.bin kind != 7");
        }
        out->file_ = std::move(file);
    }
    out->word_pool_ = out->file_.string_pool("word");
    out->word_cp_off_ = out->file_.u32_span(out->file_.section("word_cp_off"));
    out->word_cps_ = out->file_.u32_span(out->file_.section("word_cps"));
    out->freq_ = out->file_.u32_span(out->file_.section("freq"));
    out->tags_ = out->file_.string_pool("tags");
    if (out->word_pool_.empty() || out->word_cp_off_.size() != out->word_pool_.size() + 1 ||
        out->freq_.size() != out->word_pool_.size() ||
        out->word_cps_.size() != out->word_cp_off_.back()) {
        return make_error("zh_jieba_data", "jieba/dict.bin arrays mismatch");
    }
    out->word_count_ = out->word_pool_.size();
    {
        std::uint64_t total = 0;
        for (const std::uint32_t f : out->freq_) {
            total += f;
        }
        out->total_freq_ = total;
    }
    // 词表按码点升序（binary search 前提）
    for (std::size_t i = 1; i < out->word_count_; ++i) {
        const std::string_view a = out->word_pool_[i - 1];
        const std::string_view b = out->word_pool_[i];
        if (!(a < b)) {
            return make_error("zh_jieba_data", "jieba dict word pool not sorted");
        }
    }
    if (auto err = out->build_word_tag_map()) {
        return err;
    }

    // ---- finalseg HMM ----
    {
        data::GsvfFile hmm;
        if (auto err = data::GsvfFile::open(data_dir / "jieba" / "hmm.bin", &hmm)) {
            return err;
        }
        if (hmm.kind() != 8) {
            return make_error("zh_jieba_data", "jieba/hmm.bin kind != 8");
        }
        {
            const std::vector<std::string_view> states = hmm.string_pool("states");
            out->hmm_states_.reserve(states.size());
            for (const std::string_view item : states) {
                out->hmm_states_.emplace_back(item);
            }
        }
        if (out->hmm_states_.size() != 4) {
            return make_error("zh_jieba_data", "jieba/hmm.bin states != 4");
        }
        const std::vector<double> start = read_f64(hmm, "start");
        const std::vector<double> trans = read_f64(hmm, "trans");
        const std::vector<double> emit_p = read_f64(hmm, "emit_p");
        const std::span<const std::uint32_t> emit_off = hmm.u32_span(hmm.section("emit_off"));
        const std::span<const std::uint32_t> emit_cp = hmm.u32_span(hmm.section("emit_cp"));
        if (start.size() != 4 || trans.size() != 16 || emit_off.size() != 5 || emit_cp.size() != emit_p.size()) {
            return make_error("zh_jieba_data", "jieba/hmm.bin arrays mismatch");
        }
        for (int i = 0; i < 4; ++i) {
            out->hmm_start_[static_cast<std::size_t>(i)] = start[static_cast<std::size_t>(i)];
            for (int j = 0; j < 4; ++j) {
                out->hmm_trans_[i][j] = trans[static_cast<std::size_t>(i * 4 + j)];
            }
            std::vector<std::pair<char32_t, double>>& table = out->hmm_emit_[static_cast<std::size_t>(i)];
            const std::uint32_t lo = emit_off[static_cast<std::size_t>(i)];
            const std::uint32_t hi = emit_off[static_cast<std::size_t>(i) + 1];
            table.reserve(hi - lo);
            for (std::uint32_t k = lo; k < hi; ++k) {
                table.emplace_back(static_cast<char32_t>(emit_cp[k]), emit_p[k]);
            }
            std::sort(table.begin(), table.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
        }
    }

    // ---- posseg ----
    {
        data::GsvfFile pos;
        if (auto err = data::GsvfFile::open(data_dir / "jieba" / "posseg.bin", &pos)) {
            return err;
        }
        if (pos.kind() != 9) {
            return make_error("zh_jieba_data", "jieba/posseg.bin kind != 9");
        }
        {
            const std::vector<std::string_view> states = pos.string_pool("states");
            out->pos_states_.reserve(states.size());
            for (const std::string_view item : states) {
                out->pos_states_.emplace_back(item);
            }
            const std::vector<std::string_view> tags = pos.string_pool("tags");
            out->pos_tags_.reserve(tags.size());
            for (const std::string_view item : tags) {
                out->pos_tags_.emplace_back(item);
            }
        }
        const std::span<const std::uint8_t> combo_state_bytes = pos.section("combo_state");
        const std::span<const std::uint8_t> combo_tag_bytes = pos.section("combo_tag");
        const std::size_t n_combos = combo_state_bytes.size();
        if (out->pos_states_.empty() || out->pos_tags_.empty() || n_combos == 0 ||
            combo_tag_bytes.size() != n_combos) {
            return make_error("zh_jieba_data", "jieba/posseg.bin combo arrays mismatch");
        }
        std::vector<std::pair<std::string_view, std::string_view>> combos;
        combos.reserve(n_combos);
        for (std::size_t i = 0; i < n_combos; ++i) {
            const std::uint8_t si = combo_state_bytes[i];
            const std::uint8_t ti = combo_tag_bytes[i];
            if (si >= out->pos_states_.size() || ti >= out->pos_tags_.size()) {
                return make_error("zh_jieba_data", "jieba/posseg.bin combo index out of range");
            }
            combos.emplace_back(out->pos_states_[si], out->pos_tags_[ti]);
        }
        std::sort(combos.begin(), combos.end());
        for (std::size_t i = 1; i < combos.size(); ++i) {
            if (combos[i - 1] == combos[i]) {
                return make_error("zh_jieba_data", "jieba/posseg.bin duplicated combo");
            }
        }
        out->combo_state_.resize(combos.size());
        out->combo_tag_.resize(combos.size());
        for (std::size_t i = 0; i < combos.size(); ++i) {
            out->combo_state_[i] = combos[i].first.empty() ? '?' : combos[i].first[0];
            out->combo_tag_[i] = combos[i].second;
        }
        // combos 里的 string_view 指向局部 GsvfFile 的 tag pool：重建为指向持久 copy 的 view
        for (std::size_t i = 0; i < out->combo_tag_.size(); ++i) {
            const std::string_view tag = out->combo_tag_[i];
            for (const std::string& stable : out->pos_tags_) {
                if (stable == tag) {
                    out->combo_tag_[i] = stable;
                    break;
                }
            }
        }
        const std::size_t n_states = out->pos_states_.size();
        const std::size_t n_tags = out->pos_tags_.size();
        if (combos.size() != n_states * n_tags) {
            return make_error("zh_jieba_data", "jieba/posseg.bin combo count != states*tags");
        }

        out->pos_start_ = read_f64(pos, "start");
        const std::span<const std::uint32_t> trans_off = pos.u32_span(pos.section("trans_off"));
        const std::span<const std::uint32_t> trans_to = pos.u32_span(pos.section("trans_to"));
        const std::vector<double> trans_p = read_f64(pos, "trans_p");
        if (out->pos_start_.size() != n_combos || trans_off.size() != n_combos + 1 ||
            trans_to.size() != trans_p.size() || trans_off.back() != trans_to.size()) {
            return make_error("zh_jieba_data", "jieba/posseg.bin trans arrays mismatch");
        }
        out->trans_off_.assign(trans_off.begin(), trans_off.end());
        out->trans_to_.resize(trans_to.size());
        out->trans_p_ = trans_p;
        out->trans_len_.assign(n_combos, 0);
        out->trans_dense_.assign(n_combos * n_combos, kMinInf);
        for (std::size_t i = 0; i < n_combos; ++i) {
            const std::uint32_t lo = trans_off[i];
            const std::uint32_t hi = trans_off[i + 1];
            out->trans_len_[i] = static_cast<std::uint16_t>(hi - lo);
            for (std::uint32_t k = lo; k < hi; ++k) {
                const std::uint32_t to = trans_to[k];
                if (to >= n_combos) {
                    return make_error("zh_jieba_data", "jieba/posseg.bin trans target out of range");
                }
                out->trans_to_[k] = static_cast<std::uint16_t>(to);
                out->trans_dense_[i * n_combos + to] = trans_p[k];
            }
        }

        const std::span<const std::uint32_t> emit_off = pos.u32_span(pos.section("emit_off"));
        const std::span<const std::uint32_t> emit_cp = pos.u32_span(pos.section("emit_cp"));
        const std::vector<double> emit_p = read_f64(pos, "emit_p");
        if (emit_off.size() != n_combos + 1 || emit_cp.size() != emit_p.size() ||
            emit_off.back() != emit_cp.size()) {
            return make_error("zh_jieba_data", "jieba/posseg.bin emit arrays mismatch");
        }
        out->emit_off_.assign(emit_off.begin(), emit_off.end());
        out->emit_cp_sorted_.resize(emit_cp.size());
        out->emit_p_sorted_.resize(emit_cp.size());
        for (std::size_t c = 0; c < n_combos; ++c) {
            const std::uint32_t lo = emit_off[c];
            const std::uint32_t hi = emit_off[c + 1];
            std::vector<std::pair<std::uint32_t, double>> tmp;
            tmp.reserve(hi - lo);
            for (std::uint32_t k = lo; k < hi; ++k) {
                tmp.emplace_back(emit_cp[k], emit_p[k]);
            }
            std::sort(tmp.begin(), tmp.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
            for (std::size_t k = 0; k < tmp.size(); ++k) {
                out->emit_cp_sorted_[lo + k] = static_cast<char32_t>(tmp[k].first);
                out->emit_p_sorted_[lo + k] = tmp[k].second;
            }
        }

        const std::span<const std::uint32_t> char_cp = pos.u32_span(pos.section("char_cp"));
        const std::span<const std::uint32_t> char_off = pos.u32_span(pos.section("char_off"));
        const std::span<const std::uint32_t> char_combo = pos.u32_span(pos.section("char_combo"));
        if (char_cp.empty() || char_off.size() != char_cp.size() + 1 ||
            char_off.back() != char_combo.size()) {
            return make_error("zh_jieba_data", "jieba/posseg.bin char_state arrays mismatch");
        }
        for (std::size_t i = 1; i < char_cp.size(); ++i) {
            if (char_cp[i - 1] >= char_cp[i]) {
                return make_error("zh_jieba_data", "jieba/posseg.bin char_cp not sorted");
            }
        }
        out->char_cp_.assign(char_cp.begin(), char_cp.end());
        out->char_off_.assign(char_off.begin(), char_off.end());
        out->char_combo_.resize(char_combo.size());
        for (std::size_t i = 0; i < char_combo.size(); ++i) {
            if (char_combo[i] >= n_combos) {
                return make_error("zh_jieba_data", "jieba/posseg.bin char combo out of range");
            }
            out->char_combo_[i] = static_cast<std::uint16_t>(char_combo[i]);
        }
    }

    out->ready_ = true;
    return std::nullopt;
}

std::optional<Error> Jieba::build_word_tag_map() {
    const std::vector<std::string_view> tag_word = file_.string_pool("tag_word");
    const std::span<const std::uint8_t> tag_id = file_.section("tag_id");
    if (tag_word.empty() || tag_id.size() != tag_word.size()) {
        return make_error("zh_jieba_data", "jieba/dict.bin tag arrays mismatch");
    }
    for (std::size_t i = 1; i < tag_word.size(); ++i) {
        if (!(tag_word[i - 1] < tag_word[i])) {
            return make_error("zh_jieba_data", "jieba/dict.bin tag_word not sorted");
        }
    }
    tag_of_word_.assign(word_count_, 0xFF);
    std::size_t wi = 0;
    for (std::size_t ti = 0; ti < tag_word.size(); ++ti) {
        const std::string_view tag = tag_word[ti];
        while (wi < word_count_ && word_pool_[wi] < tag) {
            ++wi;
        }
        if (wi >= word_count_) {
            return make_error("zh_jieba_data", "jieba/dict.bin tag_word not found in word pool");
        }
        if (word_pool_[wi] == tag) {
            tag_of_word_[wi] = tag_id[ti];
        } else {
            return make_error("zh_jieba_data", "jieba/dict.bin tag_word not found in word pool");
        }
    }
    for (const std::uint8_t id : tag_of_word_) {
        if (id != 0xFF && id >= tags_.size()) {
            return make_error("zh_jieba_data", "jieba/dict.bin tag id out of range");
        }
    }
    return std::nullopt;
}

int Jieba::compare_word(std::size_t idx, const char32_t* cps, std::size_t n) const noexcept {
    const std::uint32_t lo = word_cp_off_[idx];
    const std::uint32_t hi = word_cp_off_[idx + 1];
    const std::size_t len = hi - lo;
    const std::size_t common = std::min(len, n);
    for (std::size_t i = 0; i < common; ++i) {
        const std::uint32_t a = word_cps_[lo + i];
        const std::uint32_t b = static_cast<std::uint32_t>(cps[i]);
        if (a != b) {
            return a < b ? -1 : 1;
        }
    }
    if (len == n) {
        return 0;
    }
    return len < n ? -1 : 1;
}

std::int64_t Jieba::find_word(const char32_t* cps, std::size_t n) const noexcept {
    std::size_t lo = 0;
    std::size_t hi = word_count_;
    while (lo < hi) {
        const std::size_t mid = lo + (hi - lo) / 2;
        if (compare_word(mid, cps, n) < 0) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if (lo < word_count_ && compare_word(lo, cps, n) == 0) {
        return static_cast<std::int64_t>(lo);
    }
    return -1;
}

int Jieba::tag_of_word(std::int64_t word_idx) const noexcept {
    if (word_idx < 0 || static_cast<std::size_t>(word_idx) >= tag_of_word_.size()) {
        return -1;
    }
    const std::uint8_t id = tag_of_word_[static_cast<std::size_t>(word_idx)];
    return id == 0xFF ? -1 : static_cast<int>(id);
}

std::string_view Jieba::tag_text(int tag_id) const noexcept {
    if (tag_id < 0 || static_cast<std::size_t>(tag_id) >= tags_.size()) {
        return "x";
    }
    return tags_[static_cast<std::size_t>(tag_id)];
}

int Jieba::hmm_state_index(char state) const noexcept {
    for (std::size_t i = 0; i < hmm_states_.size(); ++i) {
        if (hmm_states_[i].size() == 1 && hmm_states_[i][0] == state) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

std::span<const std::uint16_t> Jieba::char_states(char32_t cp) const noexcept {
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
    if (lo >= char_cp_.size() || char_cp_[lo] != static_cast<std::uint32_t>(cp)) {
        return {};
    }
    const std::uint32_t begin = char_off_[lo];
    const std::uint32_t end = char_off_[lo + 1];
    return std::span<const std::uint16_t>(char_combo_.data() + begin, end - begin);
}

double Jieba::posseg_emit(std::uint16_t combo, char32_t cp) const noexcept {
    const std::uint32_t lo = emit_off_[combo];
    const std::uint32_t hi = emit_off_[static_cast<std::size_t>(combo) + 1];
    const auto* begin = emit_cp_sorted_.data() + lo;
    const auto* end = emit_cp_sorted_.data() + hi;
    const auto* it = std::lower_bound(begin, end, static_cast<std::uint32_t>(cp));
    if (it != end && *it == static_cast<std::uint32_t>(cp)) {
        return emit_p_sorted_[static_cast<std::size_t>(it - emit_cp_sorted_.data())];
    }
    return kMinFloat;
}

std::string_view Jieba::posseg_tag(std::uint16_t combo) const noexcept {
    if (combo >= combo_tag_.size()) {
        return "x";
    }
    return combo_tag_[combo];
}

char Jieba::posseg_state(std::uint16_t combo) const noexcept {
    if (combo >= combo_state_.size()) {
        return 'x';
    }
    return combo_state_[combo];
}


// ---------------------------------------------------------------------------
// jieba 主切：DAG + route + buf + finalseg
// ---------------------------------------------------------------------------
std::vector<std::uint32_t> Jieba::route_dag_capped(const char32_t* cps, std::size_t n) const {
    const double logtotal = std::log(static_cast<double>(total_freq_));
    std::vector<double> route_p(n + 1, 0.0);
    std::vector<std::uint32_t> route_x(n + 1, 0);
    for (std::size_t idx = n; idx-- > 0;) {
        // 1) DAG[idx]（C++ ext：最多 12 项，按终点升序）
        std::size_t cand[12] = {};
        std::size_t ncand = 0;
        std::size_t points = 0;
        for (std::size_t i = idx; i < n; ++i) {
            if (points >= 12) {
                break;
            }
            const std::int64_t widx = find_word(cps + idx, i - idx + 1);
            if (widx < 0) {
                break;  // 不是前缀
            }
            if (freq_at(static_cast<std::size_t>(widx)) != 0) {
                cand[ncand++] = i;
                ++points;
            }
        }
        if (points == 0) {
            cand[0] = idx;
            ncand = 1;
        }
        // 2) route[idx] = max over x（并列取较小 x：ext 用严格 >）
        double max_freq = -2147483648.0;  // INT_MIN，与 ext 一致
        std::size_t max_x = 0;
        for (std::size_t k = 0; k < ncand; ++k) {
            const std::size_t x = cand[k];
            double fq = 1.0;
            const std::int64_t widx = find_word(cps + idx, x - idx + 1);
            if (widx >= 0) {
                const std::uint32_t f = freq_at(static_cast<std::size_t>(widx));
                if (f != 0) {
                    fq = static_cast<double>(f);
                }
            }
            const double fq_last = std::log(fq) - logtotal + route_p[x + 1];
            if (fq_last > max_freq) {
                max_freq = fq_last;
                max_x = x;
            }
        }
        route_p[idx] = max_freq;
        route_x[idx] = static_cast<std::uint32_t>(max_x);
    }
    return route_x;
}

std::vector<std::uint32_t> Jieba::route_dag_python(const char32_t* cps, std::size_t n) const {
    // posseg 走纯 Python get_DAG + calc：无 12 项上限、并列取较大 x。
    const double logtotal = std::log(static_cast<double>(total_freq_));
    std::vector<double> route_p(n + 1, 0.0);
    std::vector<std::uint32_t> route_x(n + 1, 0);
    for (std::size_t idx = n; idx-- > 0;) {
        std::size_t cand[64] = {};
        std::size_t ncand = 0;
        for (std::size_t i = idx; i < n; ++i) {
            const std::int64_t widx = find_word(cps + idx, i - idx + 1);
            if (widx < 0) {
                break;
            }
            if (freq_at(static_cast<std::size_t>(widx)) != 0) {
                if (ncand == std::size(cand)) {
                    break;  // 防御：极端长词；Python 无上限但实际不会到这
                }
                cand[ncand++] = i;
            }
        }
        if (ncand == 0) {
            cand[0] = idx;
            ncand = 1;
        }
        double max_freq = kMinInf;
        bool first = true;
        std::size_t max_x = 0;
        for (std::size_t k = 0; k < ncand; ++k) {
            const std::size_t x = cand[k];
            double fq = 1.0;
            const std::int64_t widx = find_word(cps + idx, x - idx + 1);
            if (widx >= 0) {
                const std::uint32_t f = freq_at(static_cast<std::size_t>(widx));
                if (f != 0) {
                    fq = static_cast<double>(f);
                }
            }
            const double fq_last = std::log(fq) - logtotal + route_p[x + 1];
            if (first || fq_last > max_freq || (fq_last == max_freq && x > max_x)) {
                max_freq = fq_last;
                max_x = x;
                first = false;
            }
        }
        route_p[idx] = max_freq;
        route_x[idx] = static_cast<std::uint32_t>(max_x);
    }
    return route_x;
}

void Jieba::flush_single_buf(const std::vector<char32_t>& buf, std::vector<std::string>* out) const {
    if (buf.size() == 1) {
        out->push_back(encode_cp(buf[0]));
        return;
    }
    const std::int64_t widx = find_word(buf.data(), buf.size());
    const bool truthy = widx >= 0 && freq_at(static_cast<std::size_t>(widx)) != 0;
    if (!truthy) {
        finalseg_cut(buf.data(), buf.size(), out);
    } else {
        for (const char32_t cp : buf) {
            out->push_back(encode_cp(cp));
        }
    }
}

void Jieba::cut_dag_block(const char32_t* cps, std::size_t n, std::vector<std::string>* out) const {
    if (n == 0) {
        return;
    }
    const std::vector<std::uint32_t> route = route_dag_capped(cps, n);
    std::vector<char32_t> buf;
    std::size_t x = 0;
    while (x < n) {
        const std::size_t y = static_cast<std::size_t>(route[x]) + 1;
        if (y - x == 1) {
            buf.push_back(cps[x]);
        } else {
            if (!buf.empty()) {
                flush_single_buf(buf, out);
                buf.clear();
            }
            out->push_back(cps_to_string(cps + x, y - x));
        }
        x = y;
    }
    if (!buf.empty()) {
        flush_single_buf(buf, out);
    }
}

std::vector<char> Jieba::hmm_viterbi(const char32_t* obs, std::size_t n) const {
    // jieba_fast finalseg: _jieba_fast_functions._viterbi(sentence, "BMES", ...)
    std::vector<char> route(n, 'S');
    if (n == 0) {
        return route;
    }
    const int idx_b = hmm_state_index('B');
    const int idx_e = hmm_state_index('E');
    const int idx_m = hmm_state_index('M');
    const int idx_s = hmm_state_index('S');
    if (idx_b < 0 || idx_e < 0 || idx_m < 0 || idx_s < 0) {
        return route;
    }
    const std::array<int, 4> by_char = {idx_b, idx_e, idx_m, idx_s};
    const std::array<char, 4> char_of = {'B', 'E', 'M', 'S'};
    auto emit_of = [&](int state_idx, char32_t cp) -> double {
        const auto& table = hmm_emit_[static_cast<std::size_t>(state_idx)];
        const auto it = std::lower_bound(table.begin(), table.end(), cp,
                                         [](const std::pair<char32_t, double>& a, char32_t v) { return a.first < v; });
        if (it != table.end() && it->first == cp) {
            return it->second;
        }
        return kMinFloat;
    };
    auto prev_states = [&](char y) -> std::array<char, 2> {
        switch (y) {
            case 'B':
                return {'E', 'S'};
            case 'M':
                return {'M', 'B'};
            case 'S':
                return {'S', 'E'};
            default:  // 'E'
                return {'B', 'M'};
        }
    };
    std::vector<std::array<double, 4>> v(n);
    std::vector<std::array<char, 4>> path(n);
    // init：ext 按 "BMES" 顺序遍历（顺序不影响取值）
    for (std::size_t si = 0; si < 4; ++si) {
        const double emit = emit_of(static_cast<int>(si), obs[0]);
        v[0][si] = emit + hmm_start_[si];
        path[0][si] = hmm_states_[si].empty() ? 'S' : hmm_states_[si][0];
    }
    for (std::size_t t = 1; t < n; ++t) {
        for (const char y : std::array<char, 4>{'B', 'M', 'E', 'S'}) {
            const int y_idx = y == 'B' ? idx_b : y == 'E' ? idx_e : y == 'M' ? idx_m : idx_s;
            const double em_p = emit_of(y_idx, obs[t]);
            double max_prob = kMinFloat;
            char best_state = 0;
            const std::array<char, 2> prev = prev_states(y);
            for (const char y0 : prev) {
                const int y0_idx = y0 == 'B' ? idx_b : y0 == 'E' ? idx_e : y0 == 'M' ? idx_m : idx_s;
                double prob = em_p + v[t - 1][static_cast<std::size_t>(y0_idx)] +
                              hmm_trans_[static_cast<std::size_t>(y0_idx)][static_cast<std::size_t>(y_idx)];
                if (prob > max_prob) {
                    max_prob = prob;
                    best_state = y0;
                }
            }
            if (best_state == 0) {
                best_state = prev[0] > prev[1] ? prev[0] : prev[1];
            }
            v[t][static_cast<std::size_t>(y_idx)] = max_prob;
            path[t][static_cast<std::size_t>(y_idx)] = best_state;
        }
    }
    double max_prob = v[n - 1][static_cast<std::size_t>(idx_e)];
    char best_state = 'E';
    if (v[n - 1][static_cast<std::size_t>(idx_s)] > max_prob) {
        max_prob = v[n - 1][static_cast<std::size_t>(idx_s)];
        best_state = 'S';
    }
    char now = best_state;
    for (std::size_t i = n; i-- > 0;) {
        route[i] = now;
        const int now_idx = now == 'B' ? idx_b : now == 'E' ? idx_e : now == 'M' ? idx_m : idx_s;
        now = path[i][static_cast<std::size_t>(now_idx)];
    }
    return route;
}

void Jieba::finalseg_hmm_cut(const char32_t* cps, std::size_t n, std::vector<std::string>* out) const {
    const std::vector<char> route = hmm_viterbi(cps, n);
    std::size_t begin = 0;
    std::size_t nexti = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const char pos = route[i];
        if (pos == 'B') {
            begin = i;
        } else if (pos == 'E') {
            out->push_back(cps_to_string(cps + begin, i - begin + 1));
            nexti = i + 1;
        } else if (pos == 'S') {
            out->push_back(encode_cp(cps[i]));
            nexti = i + 1;
        }
    }
    if (nexti < n) {
        out->push_back(cps_to_string(cps + nexti, n - nexti));
    }
}

void Jieba::finalseg_cut(const char32_t* cps, std::size_t n, std::vector<std::string>* out) const {
    if (n == 0) {
        return;
    }
    const std::vector<Piece> blocks = split_keep(cps, n, match_han_detail);
    for (const Piece& block : blocks) {
        if (block.len == 0) {
            continue;
        }
        if (block.is_match) {
            finalseg_hmm_cut(cps + block.begin, block.len, out);
        } else {
            const std::vector<Piece> pieces = split_keep(cps + block.begin, block.len, match_finalseg_skip);
            for (const Piece& piece : pieces) {
                if (piece.len == 0) {
                    continue;
                }
                out->push_back(cps_to_string(cps + block.begin + piece.begin, piece.len));
            }
        }
    }
}

std::optional<Error> Jieba::cut(std::string_view text, std::vector<std::string>* out) const {
    if (!ready_) {
        return make_error("zh_jieba", "Jieba not loaded");
    }
    out->clear();
    const std::vector<char32_t> cps = to_cps(text);
    if (cps.empty()) {
        return std::nullopt;
    }
    const std::vector<Piece> blocks = split_keep(cps.data(), cps.size(), match_han_default);
    for (const Piece& block : blocks) {
        if (block.len == 0) {
            continue;
        }
        if (block.is_match) {
            cut_dag_block(cps.data() + block.begin, block.len, out);
        } else {
            const std::vector<Piece> pieces = split_keep(cps.data() + block.begin, block.len, match_skip);
            for (const Piece& piece : pieces) {
                if (piece.len == 0) {
                    continue;
                }
                if (piece.is_match) {
                    out->push_back(cps_to_string(cps.data() + block.begin + piece.begin, piece.len));
                } else {
                    for (std::size_t i = 0; i < piece.len; ++i) {
                        out->push_back(encode_cp(cps[block.begin + piece.begin + i]));
                    }
                }
            }
        }
    }
    return std::nullopt;
}

std::optional<Error> Jieba::cut_for_search(std::string_view word, std::vector<std::string>* out) const {
    if (!ready_) {
        return make_error("zh_jieba", "Jieba not loaded");
    }
    out->clear();
    std::vector<std::string> words;
    if (auto err = cut(word, &words)) {
        return err;
    }
    for (const std::string& w : words) {
        const std::vector<char32_t> cps = to_cps(w);
        const std::size_t n = cps.size();
        if (n > 2) {
            for (std::size_t i = 0; i + 1 < n; ++i) {
                if (freq_truthy(cps.data() + i, 2)) {
                    out->push_back(cps_to_string(cps.data() + i, 2));
                }
            }
        }
        if (n > 3) {
            for (std::size_t i = 0; i + 2 < n; ++i) {
                if (freq_truthy(cps.data() + i, 3)) {
                    out->push_back(cps_to_string(cps.data() + i, 3));
                }
            }
        }
        out->push_back(w);
    }
    return std::nullopt;
}

bool Jieba::freq_truthy(const char32_t* cps, std::size_t n) const noexcept {
    const std::int64_t widx = find_word(cps, n);
    return widx >= 0 && freq_at(static_cast<std::size_t>(widx)) != 0;
}

// ---------------------------------------------------------------------------
// posseg
// ---------------------------------------------------------------------------
std::string Jieba::tag_for_token(const char32_t* cps, std::size_t n) const {
    const std::int64_t widx = find_word(cps, n);
    const int tag = tag_of_word(widx);
    if (tag < 0) {
        return "x";
    }
    return std::string(tag_text(tag));
}

void Jieba::posseg_cut_hmm(const char32_t* cps, std::size_t n, std::vector<WordPos>* out) const {
    const std::vector<std::uint16_t> route = posseg_viterbi(cps, n);
    std::size_t begin = 0;
    std::size_t nexti = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const char pos = posseg_state(route[i]);
        if (pos == 'B') {
            begin = i;
        } else if (pos == 'E') {
            out->push_back(WordPos{cps_to_string(cps + begin, i - begin + 1),
                                   std::string(posseg_tag(route[i]))});
            nexti = i + 1;
        } else if (pos == 'S') {
            out->push_back(WordPos{encode_cp(cps[i]), std::string(posseg_tag(route[i]))});
            nexti = i + 1;
        }
    }
    if (nexti < n) {
        out->push_back(WordPos{cps_to_string(cps + nexti, n - nexti),
                               std::string(posseg_tag(route[nexti]))});
    }
}

void Jieba::posseg_cut_detail(const char32_t* cps, std::size_t n, std::vector<WordPos>* out) const {
    if (n == 0) {
        return;
    }
    const std::vector<Piece> blocks = split_keep(cps, n, match_han_detail);
    for (const Piece& block : blocks) {
        if (block.len == 0) {
            continue;
        }
        if (block.is_match) {
            posseg_cut_hmm(cps + block.begin, block.len, out);
            continue;
        }
        const std::vector<Piece> pieces = split_keep(cps + block.begin, block.len, match_skip_detail);
        for (const Piece& piece : pieces) {
            if (piece.len == 0) {
                continue;
            }
            const char32_t first = cps[block.begin + piece.begin];
            std::string_view pos = "x";
            if (first == U'.' || is_ascii_digit_local(first)) {
                pos = "m";
            } else if (is_ascii_alnum_local(first)) {
                pos = "eng";
            }
            out->push_back(WordPos{cps_to_string(cps + block.begin + piece.begin, piece.len),
                                   std::string(pos)});
        }
    }
}

void Jieba::posseg_cut_block(const char32_t* cps, std::size_t n, std::vector<WordPos>* out) const {
    if (n == 0) {
        return;
    }
    const std::vector<std::uint32_t> route = route_dag_python(cps, n);
    std::vector<char32_t> buf;
    std::size_t x = 0;
    auto flush_buf = [&]() {
        if (buf.empty()) {
            return;
        }
        if (buf.size() == 1) {
            out->push_back(WordPos{encode_cp(buf[0]), tag_for_token(buf.data(), 1)});
        } else {
            const std::int64_t widx = find_word(buf.data(), buf.size());
            const bool truthy = widx >= 0 && freq_at(static_cast<std::size_t>(widx)) != 0;
            if (!truthy) {
                posseg_cut_detail(buf.data(), buf.size(), out);
            } else {
                for (const char32_t cp : buf) {
                    out->push_back(WordPos{encode_cp(cp), tag_for_token(&cp, 1)});
                }
            }
        }
        buf.clear();
    };
    while (x < n) {
        const std::size_t y = static_cast<std::size_t>(route[x]) + 1;
        if (y - x == 1) {
            buf.push_back(cps[x]);
        } else {
            flush_buf();
            out->push_back(WordPos{cps_to_string(cps + x, y - x), tag_for_token(cps + x, y - x)});
        }
        x = y;
    }
    flush_buf();
}

std::optional<Error> Jieba::posseg_lcut(std::string_view text, std::vector<WordPos>* out) const {
    if (!ready_) {
        return make_error("zh_jieba", "Jieba not loaded");
    }
    out->clear();
    const std::vector<char32_t> cps = to_cps(text);
    if (cps.empty()) {
        return std::nullopt;
    }
    const std::vector<Piece> blocks = split_keep(cps.data(), cps.size(), match_han_internal);
    for (const Piece& block : blocks) {
        if (block.len == 0) {
            continue;
        }
        if (block.is_match) {
            posseg_cut_block(cps.data() + block.begin, block.len, out);
            continue;
        }
        const std::vector<Piece> pieces = split_keep(cps.data() + block.begin, block.len, match_skip);
        for (const Piece& piece : pieces) {
            if (piece.len == 0) {
                continue;
            }
            if (piece.is_match) {
                out->push_back(WordPos{cps_to_string(cps.data() + block.begin + piece.begin, piece.len), "x"});
                continue;
            }
            const bool eng_block = [&]() {
                if (piece.len == 0) {
                    return false;
                }
                const char32_t first = cps[block.begin + piece.begin];
                return is_ascii_alnum_local(first);
            }();
            for (std::size_t i = 0; i < piece.len; ++i) {
                const char32_t cp = cps[block.begin + piece.begin + i];
                std::string_view pos = "x";
                if (cp == U'.' || is_ascii_digit_local(cp)) {
                    pos = "m";
                } else if (eng_block) {
                    pos = "eng";
                }
                out->push_back(WordPos{encode_cp(cp), std::string(pos)});
            }
        }
    }
    return std::nullopt;
}

std::vector<std::uint16_t> Jieba::posseg_viterbi(const char32_t* obs, std::size_t n) const {
    // jieba_fast.posseg.viterbi.viterbi 的逐行复刻（256 个 (state, tag) combo）。
    std::vector<std::uint16_t> route(n, static_cast<std::uint16_t>(0));
    if (n == 0) {
        return route;
    }
    constexpr std::size_t kStates = 256;
    std::vector<double> v(n * kStates, 0.0);
    std::vector<std::int16_t> mem(n * kStates, -1);
    std::vector<std::vector<std::uint16_t>> keys(n);
    std::vector<std::uint16_t> all_states(kStates);
    for (std::size_t i = 0; i < kStates; ++i) {
        all_states[i] = static_cast<std::uint16_t>(i);
    }
    {
        std::span<const std::uint16_t> states0 = char_states(obs[0]);
        if (states0.empty()) {
            keys[0] = all_states;
        } else {
            keys[0].assign(states0.begin(), states0.end());
        }
        for (const std::uint16_t y : keys[0]) {
            v[y] = pos_start_[y] + posseg_emit(y, obs[0]);
            mem[y] = -1;
        }
    }
    std::vector<std::uint16_t> prev;
    std::vector<std::uint16_t> obs_states;
    std::bitset<kStates> expect_next;
    for (std::size_t t = 1; t < n; ++t) {
        prev.clear();
        for (const std::uint16_t y0 : keys[t - 1]) {
            if (combo_has_trans(y0)) {
                prev.push_back(y0);
            }
        }
        if (prev.empty()) {
            prev = keys[t - 1];
        }
        expect_next.reset();
        for (const std::uint16_t y0 : prev) {
            const std::uint32_t lo = trans_off_[y0];
            const std::uint32_t hi = trans_off_[static_cast<std::size_t>(y0) + 1];
            for (std::uint32_t k = lo; k < hi; ++k) {
                expect_next.set(trans_to_[k]);
            }
        }
        obs_states.clear();
        {
            const std::span<const std::uint16_t> raw = char_states(obs[t]);
            if (raw.empty()) {
                for (std::size_t y = 0; y < kStates; ++y) {
                    if (expect_next.test(y)) {
                        obs_states.push_back(static_cast<std::uint16_t>(y));
                    }
                }
            } else {
                for (const std::uint16_t y : raw) {
                    if (expect_next.test(y)) {
                        obs_states.push_back(y);
                    }
                }
            }
        }
        if (obs_states.empty()) {
            bool any = expect_next.any();
            if (any) {
                for (std::size_t y = 0; y < kStates; ++y) {
                    if (expect_next.test(y)) {
                        obs_states.push_back(static_cast<std::uint16_t>(y));
                    }
                }
            } else {
                obs_states = all_states;
            }
        }
        keys[t] = obs_states;
        for (const std::uint16_t y : obs_states) {
            const double emit = posseg_emit(y, obs[t]);
            double best_prob = 0.0;
            std::int16_t best_state = -1;
            for (const std::uint16_t y0 : prev) {
                const double prob = v[(t - 1) * kStates + y0] +
                                    trans_dense_[static_cast<std::size_t>(y0) * kStates + y] + emit;
                if (best_state < 0 || prob > best_prob ||
                    (prob == best_prob && y0 > static_cast<std::uint16_t>(best_state))) {
                    best_prob = prob;
                    best_state = static_cast<std::int16_t>(y0);
                }
            }
            v[t * kStates + y] = best_prob;
            mem[t * kStates + y] = best_state;
        }
    }
    // 末状态：max((V[-1][y], y))，并列取较大 y
    std::uint16_t best = keys[n - 1][0];
    double best_prob = v[(n - 1) * kStates + best];
    for (const std::uint16_t y : keys[n - 1]) {
        const double prob = v[(n - 1) * kStates + y];
        if (prob > best_prob || (prob == best_prob && y > best)) {
            best_prob = prob;
            best = y;
        }
    }
    std::uint16_t state = best;
    for (std::size_t i = n; i-- > 0;) {
        route[i] = state;
        if (i > 0) {
            const std::int16_t prev_state = mem[i * kStates + state];
            state = prev_state < 0 ? state : static_cast<std::uint16_t>(prev_state);
        }
    }
    return route;
}

}  // namespace gsv::frontend::zh
