#include "frontend/lang/lang_detector.hpp"

#include <cstddef>
#include <cstring>

#include "frontend/lang/lang_chars.hpp"
#include "frontend/lang/lang_golden_tables.hpp"
#include "frontend/utf8.hpp"

namespace gsv::frontend::lang {
namespace {

// 与 fast_langdetect.LangDetectConfig 默认值一致。
constexpr std::size_t kMaxInputLength = 80;
// 规则检测器给出的未知标签：不在 lang_map 中 -> 映射为 "x"（与 fasttext 给出非中英日韩标签同效）。
constexpr const char* kUnknownLabel = "zz";

std::string to_utf8(std::u32string_view text) {
    std::string out;
    out.reserve(text.size() * 3);
    for (const char32_t cp : text) {
        utf8::append_codepoint(out, cp);
    }
    return out;
}

// fast_langdetect.LangDetector._normalize_text 的 ASCII 近似：全大写 / 大写占 80% 以上时转小写。
bool should_lower(const std::u32string& t) {
    std::size_t upper = 0;
    std::size_t alpha = 0;
    for (const char32_t cp : t) {
        if (cp >= U'A' && cp <= U'Z') {
            ++upper;
            ++alpha;
        } else if (cp >= U'a' && cp <= U'z') {
            ++alpha;
        }
    }
    if (alpha == 0) {
        return false;
    }
    if (upper == alpha) {
        return true;  // Python text.isupper()
    }
    return t.size() > 5 && static_cast<double>(upper) > 0.8 * static_cast<double>(alpha);
}

void lower_ascii(std::u32string* t) {
    for (char32_t& cp : *t) {
        if (cp >= U'A' && cp <= U'Z') {
            cp = static_cast<char32_t>(cp - U'A' + U'a');
        }
    }
}

bool has_any(std::u32string_view t, bool (*pred)(char32_t) noexcept) {
    for (const char32_t cp : t) {
        if (pred(cp)) {
            return true;
        }
    }
    return false;
}

bool all_ascii(std::u32string_view t) {
    for (const char32_t cp : t) {
        if (cp > 0x7F) {
            return false;
        }
    }
    return true;
}

}  // namespace

GoldenRuleLangDetector::GoldenRuleLangDetector(bool use_golden) : use_golden_(use_golden) {
    if (!use_golden_) {
        return;
    }
    golden_top1_.reserve(generated::kFastLangDetectRowCount * 2);
    for (std::size_t i = 0; i < generated::kFastLangDetectRowCount; ++i) {
        const auto& row = generated::kFastLangDetectRows[i];
        golden_top1_.emplace(std::string(row.text, row.text_len),
                             std::string(row.lang, std::char_traits<char>::length(row.lang)));
    }
    golden_top5_.reserve(generated::kPossibleRowCount * 2);
    for (std::size_t i = 0; i < generated::kPossibleRowCount; ++i) {
        const auto& row = generated::kPossibleRows[i];
        std::vector<std::string> langs;
        langs.reserve(row.langs_len);
        for (std::size_t k = 0; k < row.langs_len; ++k) {
            langs.emplace_back(row.langs[k]);
        }
        golden_top5_.emplace(std::string(row.text, row.text_len), std::move(langs));
    }
}

std::string GoldenRuleLangDetector::rule_detect(std::u32string_view text) {
    // fast_langdetect.LangDetector._preprocess_text：换行 -> 空格、截断 80 码点；
    // 然后 _normalize_text：全大写/大写占优时转小写（降低误判成日语的概率）。
    std::u32string t;
    t.reserve(text.size());
    for (const char32_t cp : text) {
        t.push_back(cp == U'\n' ? U' ' : cp);
    }
    if (t.size() > kMaxInputLength) {
        t.resize(kMaxInputLength);
    }
    if (should_lower(t)) {
        lower_ascii(&t);
    }

    if (has_any(t, chars::is_kana_char)) {
        return "ja";
    }
    if (has_any(t, chars::is_hangul_char)) {
        return "ko";
    }
    if (has_any(t, chars::is_zh_ja_char)) {
        return "zh";
    }
    // 纯 ASCII：fasttext 对英文/ASCII 串绝大多数给出 en（short string 也多用 en 兜底）。
    if (all_ascii(t)) {
        return "en";
    }
    // 含非 ASCII 且非 CJK/假名/谚文（重音拉丁字母、全角符号、emoji、°C、♥…）：
    // fasttext 通常给出 en 之外的语言（de/fr/tt/pl…），经 lang_map 全部落为 x。
    return kUnknownLabel;
}

bool GoldenRuleLangDetector::lookup_golden_top1(std::u32string_view text, std::string* out) const {
    const auto it = golden_top1_.find(to_utf8(text));
    if (it == golden_top1_.end()) {
        return false;
    }
    if (out != nullptr) {
        *out = it->second;
    }
    return true;
}

bool GoldenRuleLangDetector::lookup_golden_top5(std::u32string_view text, std::vector<std::string>* out) const {
    if (!use_golden_) {
        return false;
    }
    // Python: possible_detection_list 先 text.replace("\n","").strip() 再调用 fasttext；
    // 快照键是调用参数原文，因此这里先按原文查，再按处理后的文本查。
    {
        const auto it = golden_top5_.find(to_utf8(text));
        if (it != golden_top5_.end()) {
            if (out != nullptr) {
                *out = it->second;
            }
            return true;
        }
    }
    std::u32string processed;
    processed.reserve(text.size());
    for (const char32_t cp : text) {
        if (cp != U'\n') {
            processed.push_back(cp);
        }
    }
    std::size_t begin = 0;
    std::size_t end = processed.size();
    while (begin < end && chars::is_py_whitespace(processed[begin])) {
        ++begin;
    }
    while (end > begin && chars::is_py_whitespace(processed[end - 1])) {
        --end;
    }
    if (begin == 0 && end == processed.size()) {
        return false;  // 与原文相同，且原文未命中
    }
    const auto it = golden_top5_.find(to_utf8(std::u32string_view(processed).substr(begin, end - begin)));
    if (it == golden_top5_.end()) {
        return false;
    }
    if (out != nullptr) {
        *out = it->second;
    }
    return true;
}

std::string GoldenRuleLangDetector::detect(std::u32string_view text) const {
    std::string label;
    if (use_golden_ && lookup_golden_top1(text, &label)) {
        return label;
    }
    return rule_detect(text);
}

std::vector<std::string> GoldenRuleLangDetector::possible(std::u32string_view text) const {
    std::vector<std::string> labels;
    if (use_golden_ && lookup_golden_top5(text, &labels)) {
        return labels;
    }
    return {rule_detect(text)};
}

}  // namespace gsv::frontend::lang
