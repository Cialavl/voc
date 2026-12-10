#include "frontend/lang/lang_splitter.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "frontend/lang/lang_budoux.hpp"
#include "frontend/lang/lang_chars.hpp"
#include "frontend/lang/lang_detector.hpp"
#include "frontend/utf8.hpp"

namespace gsv::frontend {
namespace {

using u32 = std::u32string;
using u32view = std::u32string_view;

namespace chars = ::gsv::frontend::lang::chars;

// ---------------------------------------------------------------- 基础类型
// 与 Python 里 lang 字段取值一一对应（均为映射后的语言标签）。
enum class Tag : std::uint8_t {
    zh,
    ja,
    ko,
    en,
    x,
    digit,
    punctuation,
    newline,
};

const char* tag_name(Tag tag) noexcept {
    switch (tag) {
        case Tag::zh: return "zh";
        case Tag::ja: return "ja";
        case Tag::ko: return "ko";
        case Tag::en: return "en";
        case Tag::x: return "x";
        case Tag::digit: return "digit";
        case Tag::punctuation: return "punctuation";
        case Tag::newline: return "newline";
    }
    return "x";
}

enum class SecType : std::uint8_t { zh_ja, ko, digit, punctuation, newline, others };

// 对应 split_lang.model.SubString；Python 的 length 恒等于 len(text)（每次合并同步维护），
// 因此这里不保存 length，直接 text.size()（码点数）。
struct SubStr {
    Tag lang = Tag::x;
    u32 text;
};

// 对应 split_lang.model.SubStringSection
struct Section {
    SecType type = SecType::others;
    u32 text;
    std::vector<SubStr> substrings;
};

// ---------------------------------------------------------------- 字符串工具
u32 to_u32(std::string_view text) {
    const std::vector<char32_t> cps = utf8::to_codepoints(text);
    return u32(cps.begin(), cps.end());
}

std::string from_u32(u32view text) {
    std::string out;
    out.reserve(text.size() * 2);
    for (const char32_t cp : text) {
        utf8::append_codepoint(out, cp);
    }
    return out;
}

bool contains_kana(u32view text) noexcept {
    for (const char32_t cp : text) {
        if (chars::is_kana_char(cp)) {
            return true;
        }
    }
    return false;
}

// ---------------------------------------------------------------- full_en / full_cjk（langsegmenter.py:17-45）
// full_en 正则：^(?=.*[A-Za-z])[A-Za-z0-9\s\u0020-\u007E\u2000-\u206F\u3000-\u303F\uFF00-\uFFEF]+$
// 注意 Python 的 .* 不跨换行：至少一个 ASCII 字母必须出现在第一个 '\n' 之前。
bool full_en(u32view text) {
    bool has_letter = false;
    bool seen_newline = false;
    for (const char32_t cp : text) {
        if (cp == U'\n') {
            seen_newline = true;
            continue;
        }
        if (!seen_newline && chars::is_ascii_letter(cp)) {
            has_letter = true;
            break;
        }
    }
    if (!has_letter) {
        return false;
    }
    for (const char32_t cp : text) {
        const bool ok = chars::is_ascii_alnum(cp) || chars::is_py_whitespace(cp) ||
                        (cp >= 0x20 && cp <= 0x7E) || (cp >= 0x2000 && cp <= 0x206F) ||
                        (cp >= 0x3000 && cp <= 0x303F) || (cp >= 0xFF00 && cp <= 0xFFEF);
        if (!ok) {
            return false;
        }
    }
    return true;
}

bool in_cjk_ranges(char32_t cp, const std::vector<std::pair<char32_t, char32_t>>& ranges) noexcept {
    for (const auto& range : ranges) {
        if (cp >= range.first && cp <= range.second) {
            return true;
        }
    }
    return false;
}

// full_cjk：只保留 CJK 统一表意文字 10 个区段 + [0-9、-〜。！？.!?… /] 的字符（其余丢弃）。
u32 full_cjk(u32view text, const std::vector<std::pair<char32_t, char32_t>>& ranges) {
    u32 out;
    out.reserve(text.size());
    for (const char32_t cp : text) {
        if (in_cjk_ranges(cp, ranges) || chars::is_full_cjk_class_char(cp)) {
            out.push_back(cp);
        }
    }
    return out;
}

// ---------------------------------------------------------------- 语言标签映射
// LangSegmenter.DEFAULT_LANG_MAP（langsegmenter.py:79-88，注意它没有 de/fr/hr）
Tag map_default_lang_map(const std::string& label) noexcept {
    if (label == "zh" || label == "yue" || label == "wuu" || label == "zh-cn") {
        return Tag::zh;
    }
    if (label == "zh-tw") {
        return Tag::x;
    }
    if (label == "ko") {
        return Tag::ko;
    }
    if (label == "ja") {
        return Tag::ja;
    }
    if (label == "en") {
        return Tag::en;
    }
    return Tag::x;  // DEFAULT_LANG = "x"
}

// split_lang.config.ZH_JA_LANG_MAP
Tag map_zh_ja_lang_map(const std::string& label) noexcept {
    if (label == "zh" || label == "yue" || label == "wuu" || label == "zh-cn") {
        return Tag::zh;
    }
    if (label == "zh-tw") {
        return Tag::x;
    }
    if (label == "ja") {
        return Tag::ja;
    }
    return Tag::x;
}

// Python: left.lang in possible_detection_list(...)（lang 字段是映射后的标签字符串）。
bool possible_contains(const std::vector<std::string>& labels, Tag tag) noexcept {
    const std::string_view name(tag_name(tag));
    for (const auto& label : labels) {
        if (label == name) {
            return true;
        }
    }
    return false;
}

// ---------------------------------------------------------------- 分段引擎（split-lang 2.1.1 逐函数移植）
class SplitterEngine {
public:
    SplitterEngine(const lang::BudouxModel& ja_parser, const lang::BudouxModel& zh_parser,
                   const lang::LangDetector& detector,
                   const std::vector<std::pair<char32_t, char32_t>>& cjk_ranges)
        : ja_parser_(ja_parser),
          zh_parser_(zh_parser),
          detector_(detector),
          cjk_ranges_(cjk_ranges) {}

    std::vector<SubStr> split_by_lang(u32view text) const {
        std::vector<Section> sections = pre_split(text);
        if (sections.empty()) {
            return {};
        }
        sections = split_sections(std::move(sections));
        sections = merge_punctuation_sections(std::move(sections));
        sections = merge_newline_sections(std::move(sections));
        for (auto& section : sections) {
            if (section.type == SecType::zh_ja) {
                section.substrings = special_merge_for_zh_ja(std::move(section.substrings));
            }
        }
        std::vector<SubStr> out;
        for (auto& section : sections) {
            for (auto& sub : section.substrings) {
                out.push_back(std::move(sub));
            }
        }
        return out;
    }

private:
    // ---------------- splitter.py:104-170 pre_split
    std::vector<Section> pre_split(u32view text) const {
        // Python: text.strip()
        std::size_t begin = 0;
        std::size_t end = text.size();
        while (begin < end && chars::is_py_whitespace(text[begin])) {
            ++begin;
        }
        while (end > begin && chars::is_py_whitespace(text[end - 1])) {
            --end;
        }
        const u32view stripped = text.substr(begin, end - begin);

        std::vector<Section> sections;
        SecType current = SecType::others;
        u32 current_text;

        const auto add_substring = [&sections, &current_text](SecType type) {
            if (!current_text.empty()) {
                sections.push_back(Section{type, current_text, {}});
                current_text.clear();
            }
        };

        for (std::size_t index = 0; index < stripped.size(); ++index) {
            const char32_t ch = stripped[index];
            if (chars::is_zh_ja_char(ch)) {
                if (current != SecType::zh_ja) {
                    add_substring(current);
                    current = SecType::zh_ja;
                }
            } else if (chars::is_hangul_char(ch)) {
                if (current != SecType::ko) {
                    add_substring(current);
                    current = SecType::ko;
                }
            } else if (chars::is_py_digit(ch)) {
                if (current != SecType::digit) {
                    add_substring(current);
                    current = SecType::digit;
                }
            } else if (chars::is_punctuation(ch)) {
                if (ch == U'\'' && index > 0 && !chars::is_py_whitespace(stripped[index - 1])) {
                    // 英文里单引号属于单词，不切 section
                } else {
                    add_substring(current);
                    current = SecType::punctuation;
                }
            } else if (chars::is_py_whitespace(ch)) {
                if (ch == U'\n' || ch == U'\r') {
                    add_substring(current);
                    current = SecType::newline;
                }
                // 其它空白并入当前 section
            } else {
                if (current != SecType::others) {
                    add_substring(current);
                    current = SecType::others;
                }
            }
            current_text.push_back(ch);
        }
        add_substring(current);
        return sections;
    }

    // ---------------- splitter.py:282-299 _parse_without_zh_ja
    static std::vector<u32> parse_without_zh_ja(u32view text) {
        std::vector<u32> words;
        u32 chars;
        bool exist_space = false;
        for (const char32_t ch : text) {
            if (!chars::is_py_whitespace(ch)) {
                if (exist_space) {
                    words.push_back(chars);
                    chars.clear();
                    exist_space = false;
                }
                chars.push_back(ch);
            } else {
                exist_space = true;
                chars.push_back(ch);
            }
        }
        if (!chars.empty()) {
            words.push_back(std::move(chars));
        }
        return words;
    }

    // ---------------- splitter.py:302-342 _parse_zh_ja
    std::vector<u32> parse_zh_ja(u32view text) const {
        const std::vector<u32> jp_chunks = ja_parser_.parse(text);
        std::vector<u32> zh_chunks;
        for (const auto& chunk : jp_chunks) {
            std::vector<u32> sub = zh_parser_.parse(chunk);
            zh_chunks.insert(zh_chunks.end(), std::make_move_iterator(sub.begin()),
                             std::make_move_iterator(sub.end()));
        }
        if (zh_chunks.empty()) {
            return zh_chunks;
        }
        std::vector<u32> out;
        out.reserve(zh_chunks.size());
        out.push_back(std::move(zh_chunks[0]));
        for (std::size_t i = 1; i < zh_chunks.size(); ++i) {
            const bool left_ja_kana = contains_kana(out.back());
            const bool cur_ja_kana = contains_kana(zh_chunks[i]);
            const bool both_same = left_ja_kana == cur_ja_kana;
            const bool both_ja_kana = left_ja_kana && both_same;
            const bool both_zh = !left_ja_kana && both_same;
            if (both_ja_kana) {
                out.back() += zh_chunks[i];
            } else if (both_zh && zh_chunks[i].size() == 1) {
                out.back() += zh_chunks[i];
            } else {
                out.push_back(std::move(zh_chunks[i]));
            }
        }
        if (out.size() >= 2 && out[0].size() == 1) {
            out[1] = out[0] + out[1];
            out.erase(out.begin());
        }
        return out;
    }

    // ---------------- splitter.py:1113-1144 _init_substr_lang
    std::vector<SubStr> init_substr_lang(const std::vector<u32>& texts, SecType type) const {
        std::vector<SubStr> out;
        out.reserve(texts.size());
        for (const auto& text : texts) {
            out.push_back(SubStr{classify(text, type), text});
        }
        return out;
    }

    // detect_lang_combined + lang_map.get(cur_lang, default_lang="x")
    Tag classify(u32view text, SecType type) const {
        if (type == SecType::zh_ja) {
            if (contains_kana(text)) {
                return Tag::ja;
            }
            return map_zh_ja_lang_map(detector_.detect(text));
        }
        return map_default_lang_map(detector_.detect(text));
    }

    // ---------------- splitter.py:172-255 _split
    std::vector<Section> split_sections(std::vector<Section> sections) const {
        for (auto& section : sections) {
            switch (section.type) {
                case SecType::punctuation:
                    section.substrings.push_back(SubStr{Tag::punctuation, section.text});
                    break;
                case SecType::digit:
                    section.substrings.push_back(SubStr{Tag::digit, section.text});
                    break;
                case SecType::newline:
                    section.substrings.push_back(SubStr{Tag::newline, section.text});
                    break;
                case SecType::ko:
                    section.substrings.push_back(SubStr{Tag::ko, section.text});
                    break;
                case SecType::zh_ja: {
                    const std::vector<u32> texts = parse_zh_ja(section.text);
                    section.substrings = init_substr_lang(texts, SecType::zh_ja);
                    break;
                }
                case SecType::others: {
                    const std::vector<u32> texts = parse_without_zh_ja(section.text);
                    section.substrings = init_substr_lang(texts, SecType::others);
                    break;
                }
            }
        }
        smart_merge_all(&sections);
        return sections;
    }

    // ---------------- splitter.py:259-279 _smart_merge_all
    void smart_merge_all(std::vector<Section>* sections) const {
        for (auto& section : *sections) {
            if (section.type == SecType::punctuation || section.type == SecType::newline) {
                continue;
            }
            section.substrings = smart_merge(std::move(section.substrings));
        }
    }

    // ---------------- splitter.py:344-393 _smart_merge
    // 注：Python 的 _get_languages 只计算 cur_lang 后丢弃（源码 bug，无副作用），故省略。
    std::vector<SubStr> smart_merge(std::vector<SubStr> substrings) const {
        substrings = merge_substrings(std::move(substrings));
        merge_middle_substr_to_two_side(&substrings);
        substrings = merge_substrings(std::move(substrings));
        merge_middle_substr_to_two_side(&substrings);
        substrings = merge_substrings(std::move(substrings));
        fill_unknown_language(&substrings);
        merge_side_substr_to_near(&substrings);
        substrings = merge_substrings(std::move(substrings));
        merge_middle_substr_to_two_side(&substrings);
        substrings = merge_substrings(std::move(substrings));
        return substrings;
    }

    // ---------------- splitter.py:575-590 _merge_substrings
    static std::vector<SubStr> merge_substrings(std::vector<SubStr> substrings) {
        std::vector<SubStr> out;
        out.reserve(substrings.size());
        bool has_last = false;
        Tag last = Tag::x;
        for (auto& block : substrings) {
            const Tag cur_lang = block.lang;
            if (!has_last || cur_lang != last) {
                out.push_back(std::move(block));
            } else {
                out.back().text += block.text;
            }
            has_last = true;
            last = cur_lang;
        }
        return out;
    }

    // ---------------- splitter.py:395-459 _merge_middle_substr_to_two_side
    void merge_middle_substr_to_two_side(std::vector<SubStr>* substrings) const {
        const std::size_t n = substrings->size();
        if (n <= 2) {
            return;
        }
        for (std::size_t index = 0; index + 2 < n; ++index) {
            SubStr& left = (*substrings)[index];
            SubStr& middle = (*substrings)[index + 1];
            SubStr& right = (*substrings)[index + 2];
            if (left.lang == right.lang && left.lang != Tag::x && left.lang != Tag::newline) {
                if (is_merge_middle_to_two_side(left, middle, right)) {
                    middle.lang = left.lang;
                }
            }
        }
    }

    bool is_merge_middle_to_two_side(const SubStr& left, const SubStr& middle, const SubStr& right) const {
        const bool middle_contains_no_kana = !contains_kana(middle.text);
        const bool middle_lang_possible_same_as_left =
            middle_contains_no_kana && possible_contains(detector_.possible(middle.text), left.lang);
        const bool middle_lang_is_x = middle.lang == Tag::x;
        const bool middle_short_and_two_side_long = middle.text.size() <= 4 &&
                                                    left.text.size() + right.text.size() >= 6 &&
                                                    middle_contains_no_kana;
        return middle_lang_possible_same_as_left || middle_lang_is_x || middle_short_and_two_side_long;
    }

    bool is_cur_short_and_near_long(const SubStr& cur, const SubStr& near) const {
        const bool cur_no_kana = !contains_kana(cur.text);
        const bool near_no_kana = !contains_kana(near.text);
        const bool both_no_kana = cur_no_kana && near_no_kana;
        const bool near_long_zh =
            near.text.size() > cur.text.size() && near.text.size() >= 6 && near.lang == Tag::zh;
        const bool cur_short_and_near_is_zh_and_long = near_long_zh && both_no_kana;
        const bool cur_lang_possible_same_as_near =
            both_no_kana && possible_contains(detector_.possible(cur.text), near.lang);
        return cur_short_and_near_is_zh_and_long || cur_lang_possible_same_as_near;
    }

    // ---------------- splitter.py:534-556 _get_nearest_lang_with_direction
    static Tag nearest_lang(const std::vector<SubStr>& substrings, std::size_t index, bool search_left) {
        if (search_left) {
            for (std::size_t i = 1; i <= index; ++i) {
                const std::size_t j = index - i;
                if (substrings[j].lang != Tag::x && substrings[j].lang != Tag::digit) {
                    return substrings[j].lang;
                }
            }
        } else {
            for (std::size_t i = 1; index + i < substrings.size(); ++i) {
                const std::size_t j = index + i;
                if (substrings[j].lang != Tag::x && substrings[j].lang != Tag::digit) {
                    return substrings[j].lang;
                }
            }
        }
        return substrings[index].lang;
    }

    // ---------------- splitter.py:558-573 _get_merge_direction
    static bool merge_direction_is_left(const std::vector<SubStr>& substrings, std::size_t index) {
        if (index == 0) {
            return false;
        }
        if (index == substrings.size() - 1) {
            return true;
        }
        return substrings[index - 1].text.size() >= substrings[index + 1].text.size();
    }

    // ---------------- splitter.py:510-532 _fill_unknown_language
    void fill_unknown_language(std::vector<SubStr>* substrings) const {
        for (std::size_t index = 0; index < substrings->size(); ++index) {
            if ((*substrings)[index].lang != Tag::x) {
                continue;
            }
            if (index == 0) {
                (*substrings)[index].lang = nearest_lang(*substrings, index, false);
            } else if (index == substrings->size() - 1) {
                (*substrings)[index].lang = nearest_lang(*substrings, index, true);
            } else {
                (*substrings)[index].lang =
                    nearest_lang(*substrings, index, merge_direction_is_left(*substrings, index));
            }
        }
    }

    // ---------------- splitter.py:461-508 _merge_side_substr_to_near
    void merge_side_substr_to_near(std::vector<SubStr>* substrings) const {
        if (substrings->empty()) {
            return;
        }
        bool is_lang_x = (*substrings)[0].lang == Tag::x;
        bool cur_short_near_long = false;
        bool same_lang_with_near = false;
        if (substrings->size() >= 2) {
            cur_short_near_long = is_cur_short_and_near_long((*substrings)[0], (*substrings)[1]);
            same_lang_with_near =
                (*substrings)[1].text.size() <= 5 &&
                possible_contains(detector_.possible((*substrings)[0].text), (*substrings)[1].lang);
        }
        if (is_lang_x || cur_short_near_long || same_lang_with_near) {
            (*substrings)[0].lang = nearest_lang(*substrings, 0, false);
        }

        is_lang_x = substrings->back().lang == Tag::x;
        cur_short_near_long = false;
        same_lang_with_near = false;
        if (substrings->size() >= 2) {
            cur_short_near_long =
                is_cur_short_and_near_long(substrings->back(), (*substrings)[substrings->size() - 2]);
            same_lang_with_near =
                (*substrings)[substrings->size() - 2].text.size() <= 5 &&
                possible_contains(detector_.possible(substrings->back().text),
                                  (*substrings)[substrings->size() - 2].lang);
        }
        if (is_lang_x || cur_short_near_long || same_lang_with_near) {
            substrings->back().lang = nearest_lang(*substrings, substrings->size() - 1, true);
        }
    }

    // ---------------- splitter.py:949-977 _merge_substrings_across_punctuation
    static std::vector<SubStr> merge_substrings_across_punctuation(std::vector<SubStr> substrings) {
        std::vector<SubStr> out;
        out.reserve(substrings.size());
        bool has_last = false;
        Tag last_lang = Tag::x;
        for (auto& substring : substrings) {
            const Tag cur_lang = substring.lang;
            if (!out.empty()) {
                if (cur_lang == Tag::punctuation) {
                    out.back().text += substring.text;
                } else if (!has_last || cur_lang == last_lang) {
                    out.back().text += substring.text;
                    if (out.back().lang == Tag::punctuation) {
                        out.back().lang = cur_lang;
                    }
                } else {
                    out.push_back(std::move(substring));
                }
            } else {
                out.push_back(std::move(substring));
            }
            has_last = true;
            last_lang = cur_lang;
        }
        return out;
    }

    // ---------------- splitter.py:980-1111 _merge_substrings_across_punctuation_based_on_sections
    std::vector<Section> merge_punctuation_sections(std::vector<Section> sections) const {
        if (sections.empty()) {
            return sections;
        }
        std::vector<Section> new_sections;
        new_sections.reserve(sections.size());
        new_sections.push_back(std::move(sections[0]));
        for (std::size_t index = 1; index < sections.size(); ++index) {
            Section& current = sections[index];
            const bool one_of = new_sections.back().type == SecType::punctuation ||
                                current.type == SecType::punctuation;
            if (!one_of) {
                new_sections.push_back(std::move(current));
                continue;
            }
            const bool prev_is_punct = new_sections.back().type == SecType::punctuation;
            const bool prev_merge_allowed =
                !new_sections.back().substrings.empty() && !new_sections.back().substrings[0].text.empty();
            const bool cur_merge_allowed =
                !current.substrings.empty() && !current.substrings[0].text.empty();
            if (prev_is_punct && prev_merge_allowed) {
                // 前一个是 punctuation section：把当前 section 并入，类型改为当前类型
                new_sections.back().text += current.text;
                new_sections.back().type = current.type;
                new_sections.back().substrings.back().text += current.substrings[0].text;
                new_sections.back().substrings.back().lang = current.substrings[0].lang;
                for (std::size_t k = 1; k < current.substrings.size(); ++k) {
                    new_sections.back().substrings.push_back(std::move(current.substrings[k]));
                }
            } else if (current.type == SecType::punctuation && cur_merge_allowed) {
                // 当前是 punctuation section：并入前一个 section（保持前一 section 类型）
                new_sections.back().text += current.text;
                new_sections.back().substrings.back().text += current.substrings[0].text;
                for (std::size_t k = 1; k < current.substrings.size(); ++k) {
                    new_sections.back().substrings.push_back(std::move(current.substrings[k]));
                }
            } else {
                new_sections.push_back(std::move(current));
            }
        }

        // 合并相邻同类型 section
        std::vector<Section> merged;
        merged.reserve(new_sections.size());
        merged.push_back(std::move(new_sections[0]));
        for (std::size_t index = 1; index < new_sections.size(); ++index) {
            if (merged.back().type == new_sections[index].type) {
                merged.back().text += new_sections[index].text;
                for (auto& sub : new_sections[index].substrings) {
                    merged.back().substrings.push_back(std::move(sub));
                }
            } else {
                merged.push_back(std::move(new_sections[index]));
            }
        }
        // Python 此处会重算 SubString.index；该字段不参与任何判定，C++ 省略。
        for (auto& section : merged) {
            section.substrings = merge_substrings_across_punctuation(std::move(section.substrings));
        }
        return merged;
    }

    // ---------------- splitter.py:684-713 _merge_substrings_across_newline
    static std::vector<SubStr> merge_substrings_across_newline(std::vector<SubStr> substrings) {
        std::vector<SubStr> out;
        out.reserve(substrings.size());
        bool has_last = false;
        Tag last_lang = Tag::x;
        for (auto& substring : substrings) {
            const Tag cur_lang = substring.lang;
            if (!out.empty()) {
                if (cur_lang == Tag::newline) {
                    out.back().text += substring.text;
                } else if (!has_last || cur_lang == last_lang) {
                    out.back().text += substring.text;
                    if (out.back().lang == Tag::newline) {
                        out.back().lang = cur_lang;
                    }
                } else {
                    out.push_back(std::move(substring));
                }
            } else {
                out.push_back(std::move(substring));
            }
            has_last = true;
            last_lang = cur_lang;
        }
        return out;
    }

    // ---------------- splitter.py:715-804 _merge_substrings_across_newline_based_on_sections
    std::vector<Section> merge_newline_sections(std::vector<Section> sections) const {
        if (sections.empty()) {
            return sections;
        }
        std::vector<Section> new_sections;
        new_sections.reserve(sections.size());
        new_sections.push_back(std::move(sections[0]));
        for (std::size_t index = 1; index < sections.size(); ++index) {
            Section& current = sections[index];
            if (new_sections.back().type == SecType::newline) {
                new_sections.back().type = current.type;
                new_sections.back().text += current.text;
                for (auto& sub : current.substrings) {
                    new_sections.back().substrings.push_back(std::move(sub));
                }
            } else if (current.type == SecType::newline) {
                new_sections.back().text += current.text;
                for (auto& sub : current.substrings) {
                    new_sections.back().substrings.push_back(std::move(sub));
                }
            } else {
                new_sections.push_back(std::move(current));
            }
        }

        // 合并相邻同类型 section
        std::vector<Section> merged;
        merged.reserve(new_sections.size());
        merged.push_back(std::move(new_sections[0]));
        for (std::size_t index = 1; index < new_sections.size(); ++index) {
            if (merged.back().type == new_sections[index].type) {
                merged.back().text += new_sections[index].text;
                for (auto& sub : new_sections[index].substrings) {
                    merged.back().substrings.push_back(std::move(sub));
                }
            } else {
                merged.push_back(std::move(new_sections[index]));
            }
        }
        for (auto& section : merged) {
            section.substrings = merge_substrings_across_newline(std::move(section.substrings));
        }
        return merged;
    }

    // ---------------- splitter.py:592-682 _special_merge_for_zh_ja
    static std::vector<SubStr> special_merge_for_zh_ja(std::vector<SubStr> substrings) {
        if (substrings.size() == 1) {
            return substrings;
        }
        std::vector<SubStr> out;
        out.reserve(substrings.size());
        std::size_t cnt_zh = 0;
        std::size_t cnt_ja = 0;
        std::size_t cnt_x = 0;
        std::size_t cnt_digit = 0;
        std::size_t cnt_punctuation = 0;
        std::size_t cnt_newline = 0;
        std::size_t index = 0;
        while (index < substrings.size()) {
            const SubStr& current = substrings[index];
            const std::size_t cur_len = current.text.size();
            switch (current.lang) {
                case Tag::zh: cnt_zh += cur_len; break;
                case Tag::ja: cnt_ja += cur_len; break;
                case Tag::x: cnt_x += cur_len; break;
                case Tag::digit: cnt_digit += cur_len; break;
                case Tag::punctuation: cnt_punctuation += cur_len; break;
                case Tag::newline: cnt_newline += cur_len; break;
                default: break;  // Python 会 KeyError；ZH_JA section 不可能出现其它标签
            }
            if (index == 0) {
                const bool next_zh_ja = substrings[1].lang == Tag::zh || substrings[1].lang == Tag::ja;
                const bool cur_zh_ja_x = current.lang == Tag::zh || current.lang == Tag::ja ||
                                         current.lang == Tag::x;
                if (next_zh_ja && cur_zh_ja_x && cur_len * 10 < substrings[1].text.size()) {
                    out.push_back(SubStr{substrings[1].lang, current.text + substrings[1].text});
                    ++index;
                } else {
                    out.push_back(current);
                }
            } else if (index == substrings.size() - 1) {
                SubStr& left = out.back();
                const bool left_zh_ja = left.lang == Tag::zh || left.lang == Tag::ja;
                const bool cur_zh_ja_x = current.lang == Tag::zh || current.lang == Tag::ja ||
                                         current.lang == Tag::x;
                if (left_zh_ja && cur_zh_ja_x && cur_len * 10 < left.text.size()) {
                    left.text += current.text;
                    ++index;
                } else {
                    out.push_back(current);
                }
            } else {
                SubStr& left = out.back();
                const SubStr& right = substrings[index + 1];
                const bool left_zh_ja = left.lang == Tag::zh || left.lang == Tag::ja;
                if (left.lang == right.lang && left_zh_ja && current.lang != Tag::en &&
                    cur_len * 10 < left.text.size() + right.text.size()) {
                    left.text += current.text;
                    left.text += right.text;
                    ++index;
                } else {
                    out.push_back(current);
                }
            }
            ++index;
        }

        // 若存在 x，则把 x 改成出现长度最多的语言（Python max(dict, key=dict.get) 取第一个最大值；
        // dict 插入序为 zh/ja/x/digit/punctuation/newline）。
        if (cnt_x > 0) {
            Tag max_lang = Tag::zh;
            std::size_t best = cnt_zh;
            bool first = true;
            const std::array<std::pair<Tag, std::size_t>, 6> counts = {{
                {Tag::zh, cnt_zh},
                {Tag::ja, cnt_ja},
                {Tag::x, cnt_x},
                {Tag::digit, cnt_digit},
                {Tag::punctuation, cnt_punctuation},
                {Tag::newline, cnt_newline},
            }};
            for (const auto& [tag, count] : counts) {
                if (first || count > best) {
                    best = count;
                    max_lang = tag;
                    first = false;
                }
            }
            for (auto& sub : out) {
                if (sub.lang == Tag::x) {
                    sub.lang = max_lang;
                }
            }
        }
        // 若 ja 长度 >= zh 长度 * 10，则把 zh 改成 ja
        if (cnt_ja >= cnt_zh * 10) {
            for (auto& sub : out) {
                if (sub.lang == Tag::zh) {
                    sub.lang = Tag::ja;
                }
            }
        }
        return merge_substrings(std::move(out));
    }

    const lang::BudouxModel& ja_parser_;
    const lang::BudouxModel& zh_parser_;
    const lang::LangDetector& detector_;
    const std::vector<std::pair<char32_t, char32_t>>& cjk_ranges_;
};

// ---------------------------------------------------------------- LangSegmenter.getTexts（langsegmenter.py:90-213）
// 前置：split_by_lang 的输出（LangSplitter 语义）。这里逐条移植它的后处理：
//   digit 暂存 / full_en 覆盖 / 非 ja 的假名二次切分 / 非 ko 的谚文二次切分 /
//   x 语言 full_cjk 过滤（会丢字符）/ digit 归属规则 / x 语言回填 / 相邻同语言合并。
// 默认支持 zh 混读；all_zh 对应 LangSegmenter.getTexts(text, "zh")。

struct Item {
    Tag lang = Tag::x;
    u32 text;
};

bool is_jako_char(char32_t cp, bool korean) noexcept {
    return korean ? chars::is_jako_ko_char(cp) : chars::is_jako_ja_char(cp);
}

// split_jako(tag_lang, item)：正则
//   ([KANA]+(?:[SEP]+[KANA]*)*)  —— 等价于：从 KANA 开始，贪心吞掉 KANA/SEP 连续段。
std::vector<Item> split_jako(Tag tag_lang, const Item& item) {
    const bool korean = tag_lang == Tag::ko;
    std::vector<Item> out;
    std::size_t tag = 0;
    std::size_t pos = 0;
    const u32& text = item.text;
    while (pos < text.size()) {
        if (!is_jako_char(text[pos], korean)) {
            ++pos;
            continue;
        }
        const std::size_t begin = pos;
        std::size_t end = pos;
        while (end < text.size() && is_jako_char(text[end], korean)) {
            ++end;
        }
        while (end < text.size() && (is_jako_char(text[end], korean) || chars::is_jako_sep(text[end]))) {
            ++end;
        }
        if (begin > tag) {
            out.push_back(Item{item.lang, text.substr(tag, begin - tag)});
        }
        out.push_back(Item{tag_lang, text.substr(begin, end - begin)});
        tag = end;
        pos = end;
    }
    if (tag < text.size()) {
        out.push_back(Item{item.lang, text.substr(tag)});
    }
    return out;
}

void merge_lang_item(std::vector<Item>* list, Item item) {
    if (!list->empty() && item.lang == list->back().lang) {
        list->back().text += item.text;
    } else {
        list->push_back(std::move(item));
    }
}

bool is_digit_join_punct(char32_t cp) noexcept {
    return cp == U',' || cp == U'.' || cp == U'!' || cp == U'?' || cp == 0xFF0C || cp == 0x3002 ||
           cp == 0xFF01 || cp == 0xFF1F;
}

std::vector<Item> get_texts(const std::vector<SubStr>& substrings,
                            const std::vector<std::pair<char32_t, char32_t>>& cjk_ranges,
                            std::optional<Tag> forced) {
    std::vector<Item> lang_list;
    bool have_num = false;
    for (const auto& sub : substrings) {
        Item dict_item{sub.lang, sub.text};
        if (dict_item.lang == Tag::digit) {
            have_num = true;
            merge_lang_item(&lang_list, std::move(dict_item));
            continue;
        }
        if (full_en(dict_item.text)) {
            dict_item.lang = Tag::en;
            merge_lang_item(&lang_list, std::move(dict_item));
            continue;
        }
        if (forced) {
            dict_item.lang = *forced;
            merge_lang_item(&lang_list, std::move(dict_item));
            continue;
        }
        // default_lang == "" 分支
        std::vector<Item> ja_list;
        if (dict_item.lang != Tag::ja) {
            ja_list = split_jako(Tag::ja, dict_item);
        }
        if (ja_list.empty()) {
            ja_list.push_back(dict_item);
        }
        std::vector<Item> temp_list;
        for (const auto& ja_item : ja_list) {
            std::vector<Item> ko_list;
            if (ja_item.lang != Tag::ko) {
                ko_list = split_jako(Tag::ko, ja_item);
            }
            if (!ko_list.empty()) {
                for (auto& ko_item : ko_list) {
                    temp_list.push_back(std::move(ko_item));
                }
            } else {
                temp_list.push_back(ja_item);
            }
        }
        if (temp_list.size() == 1) {
            if (dict_item.lang == Tag::x) {
                u32 cjk_text = full_cjk(dict_item.text, cjk_ranges);
                if (!cjk_text.empty()) {
                    merge_lang_item(&lang_list, Item{Tag::zh, std::move(cjk_text)});
                } else {
                    merge_lang_item(&lang_list, std::move(dict_item));
                }
                continue;
            }
            merge_lang_item(&lang_list, std::move(dict_item));
            continue;
        }
        for (auto& temp_item : temp_list) {
            if (temp_item.lang == Tag::x) {
                u32 cjk_text = full_cjk(temp_item.text, cjk_ranges);
                if (!cjk_text.empty()) {
                    merge_lang_item(&lang_list, Item{Tag::zh, std::move(cjk_text)});
                } else {
                    merge_lang_item(&lang_list, std::move(temp_item));
                }
            } else {
                merge_lang_item(&lang_list, std::move(temp_item));
            }
        }
    }

    if (have_num) {
        std::vector<Item> temp_list = std::move(lang_list);
        lang_list.clear();
        for (std::size_t i = 0; i < temp_list.size(); ++i) {
            Item& temp_item = temp_list[i];
            if (temp_item.lang == Tag::digit) {
                if (forced) {
                    temp_item.lang = *forced;
                } else if (!lang_list.empty() && i == temp_list.size() - 1) {
                    temp_item.lang = lang_list.back().lang;
                } else if (lang_list.empty() && i < temp_list.size() - 1) {
                    temp_item.lang = temp_list[1].lang;
                } else if (!lang_list.empty() && i < temp_list.size() - 1) {
                    if (lang_list.back().lang == temp_list[i + 1].lang) {
                        temp_item.lang = lang_list.back().lang;
                    } else if (!lang_list.back().text.empty() &&
                               is_digit_join_punct(lang_list.back().text.back())) {
                        temp_item.lang = temp_list[i + 1].lang;
                    } else if (!temp_list[i + 1].text.empty() &&
                               is_digit_join_punct(temp_list[i + 1].text.front())) {
                        temp_item.lang = lang_list.back().lang;
                    } else if (!temp_item.text.empty() &&
                               (temp_item.text.back() == 0x3002 || temp_item.text.back() == U'.')) {
                        temp_item.lang = lang_list.back().lang;
                    } else if (lang_list.back().text.size() >= temp_list[i + 1].text.size()) {
                        temp_item.lang = lang_list.back().lang;
                    } else {
                        temp_item.lang = temp_list[i + 1].lang;
                    }
                } else {
                    temp_item.lang = Tag::zh;
                }
            }
            merge_lang_item(&lang_list, std::move(temp_item));
        }
    }

    // 最终 x 过滤（x 语言按前一段/后一段/zh 回填）
    std::vector<Item> temp_list = std::move(lang_list);
    lang_list.clear();
    for (auto& temp_item : temp_list) {
        if (temp_item.lang == Tag::x) {
            if (!lang_list.empty()) {
                temp_item.lang = lang_list.back().lang;
            } else if (temp_list.size() > 1) {
                temp_item.lang = temp_list[1].lang;
            } else {
                temp_item.lang = Tag::zh;
            }
        }
        merge_lang_item(&lang_list, std::move(temp_item));
    }
    return lang_list;
}

// ---------------------------------------------------------------- 数据加载与进程级缓存
struct LangPack {
    lang::BudouxModel ja;
    lang::BudouxModel zh;
    std::unique_ptr<lang::LangDetector> detector;
    std::vector<std::pair<char32_t, char32_t>> cjk_ranges;
};

Error make_error(std::string code, std::string message) {
    return Error{std::move(code), std::move(message), "lang.bin/langsegmenter"};
}

std::optional<Error> load_pack(const data::FrontendData& frontend_data, LangPack* out) {
    data::GsvfFile file;
    if (auto err = data::GsvfFile::open(frontend_data.dir() / "lang.bin", &file)) {
        return err;
    }
    LangPack pack;
    const auto model = frontend_data.dir() / "lang" / "lid.176.bin";
    try {
        if (std::filesystem::is_regular_file(model)) pack.detector = lang::load_fasttext_detector(model);
        else pack.detector = std::make_unique<lang::GoldenRuleLangDetector>();
    } catch (const std::exception& error) {
        const auto path = model.u8string();
        return Error{"frontend_data", error.what(), std::string(path.begin(), path.end())};
    }
    if (auto err = lang::BudouxModel::load(file, "ja", &pack.ja)) {
        return err;
    }
    if (auto err = lang::BudouxModel::load(file, "zh", &pack.zh)) {
        return err;
    }
    const auto range_bytes = file.section("fullcjk_ranges");
    const auto ranges = file.u32_span(range_bytes);
    if (ranges.size() != 20) {
        return make_error("frontend_data", "lang.bin fullcjk_ranges must have 20 u32 entries");
    }
    for (std::size_t i = 0; i + 1 < ranges.size(); i += 2) {
        pack.cjk_ranges.emplace_back(ranges[i], ranges[i + 1]);
    }
    *out = std::move(pack);
    return std::nullopt;
}

std::string cache_key(const data::FrontendData& frontend_data) {
    // 纯字符串规范化（不触碰文件系统）：缓存键只用于同一 data_dir 的重复调用。
    const std::u8string u8 = frontend_data.dir().lexically_normal().u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

struct PackCache {
    std::mutex mutex;
    std::unordered_map<std::string, std::shared_ptr<const LangPack>> packs;
};

PackCache& pack_cache() {
    static PackCache cache;
    return cache;
}

std::optional<Error> get_pack(const data::FrontendData& frontend_data, std::shared_ptr<const LangPack>* out) {
    const std::string key = cache_key(frontend_data);
    {
        std::lock_guard<std::mutex> lock(pack_cache().mutex);
        const auto it = pack_cache().packs.find(key);
        if (it != pack_cache().packs.end()) {
            *out = it->second;
            return std::nullopt;
        }
    }
    auto pack = std::make_shared<LangPack>();
    if (auto err = load_pack(frontend_data, pack.get())) {
        return err;
    }
    {
        std::lock_guard<std::mutex> lock(pack_cache().mutex);
        pack_cache().packs.emplace(key, pack);
    }
    *out = std::move(pack);
    return std::nullopt;
}

std::optional<Error> lang_split_impl(std::string_view text, const data::FrontendData& data,
                                    const lang::LangDetector* detector_override,
                                    std::vector<LangPiece>* out, LangSplitMode mode) {
    if (out == nullptr) {
        return Error{"lang_split", "out == nullptr", ""};
    }
    out->clear();
    if (text.empty()) {
        // Python: LangSegmenter.getTexts("") 会在 _merge_substrings_across_punctuation_based_on_sections
        // 里对空 sections 取 sections[0] -> IndexError；上层（pre_seg/get_phones_and_bert）不会传入空文本。
        // 这里返回空列表，避免无意义的错误。
        return std::nullopt;
    }

    std::shared_ptr<const LangPack> pack;
    if (auto err = get_pack(data, &pack)) {
        return err;
    }
    const lang::LangDetector& detector =
        detector_override != nullptr ? *detector_override : *pack->detector;

    const u32 codepoints = to_u32(text);
    const SplitterEngine engine(pack->ja, pack->zh, detector, pack->cjk_ranges);
    const std::vector<SubStr> split = engine.split_by_lang(codepoints);
    std::optional<Tag> forced;
    if (mode == LangSplitMode::force_chinese) forced = Tag::zh;
    if (mode == LangSplitMode::force_japanese) forced = Tag::ja;
    if (mode == LangSplitMode::force_korean) forced = Tag::ko;
    const std::vector<Item> items = get_texts(split, pack->cjk_ranges, forced);

    // 对应 TextPreprocessor.get_phones_and_bert:159-169：相邻 en+en / 非en+非en 合并，
    // 非 en 段的目标语种统一记为用户语言（LangPiece 只保留 is_en，语言由调用方按目标语种处理）。
    out->reserve(items.size());
    for (const auto& item : items) {
        const bool is_en = item.lang == Tag::en;
        std::string piece = from_u32(item.text);
        if (mode == LangSplitMode::detect && item.lang != Tag::en && item.lang != Tag::zh &&
            item.lang != Tag::ja && item.lang != Tag::ko) {
            return Error{"unsupported_language", std::string("No native frontend for ") + tag_name(item.lang),
                         std::move(piece)};
        }
        if (mode != LangSplitMode::detect && !out->empty() && out->back().is_en == is_en) {
            out->back().text += piece;
        } else {
            auto detected = Lang::zh;
            if (is_en) detected = Lang::en;
            if (item.lang == Tag::ja) detected = Lang::ja;
            if (item.lang == Tag::ko) detected = Lang::ko;
            out->push_back(LangPiece{is_en, std::move(piece), detected});
        }
    }
    return std::nullopt;
}

}  // namespace

std::optional<Error> lang_split(std::string_view text, const data::FrontendData& data,
                                std::vector<LangPiece>* out, LangSplitMode mode) {
    return lang_split_impl(text, data, nullptr, out, mode);
}

std::optional<Error> lang_split_with_detector(std::string_view text, const data::FrontendData& data,
                                              const lang::LangDetector& detector,
                                              std::vector<LangPiece>* out) {
    return lang_split_impl(text, data, &detector, out, LangSplitMode::merge_non_english);
}

}  // namespace gsv::frontend
