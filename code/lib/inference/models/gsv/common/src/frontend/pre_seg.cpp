#include "frontend/pre_seg.hpp"

#include <algorithm>
#include <stdexcept>

#include "frontend/utf8.hpp"

namespace gsv::frontend {
namespace {

using gsv::utf8::at;
using gsv::utf8::contains;
using gsv::utf8::from_codepoints;
using gsv::utf8::length;
using gsv::utf8::to_codepoints;

std::vector<char32_t> make_set(std::string_view utf8_chars) { return to_codepoints(utf8_chars); }

// Python: 文本里是否存在 W 之外的字符（W = 非 [A-Za-z0-9_] 且 Unicode 字母数字）
bool has_word_char(std::string_view text) {
    for (std::size_t pos = 0; pos < text.size();) {
        const auto d = gsv::utf8::decode_at(text, pos);
        if (gsv::utf8::is_word_codepoint(d.cp)) {
            return true;
        }
        pos += d.bytes;
    }
    return false;
}

// Python: text[-1]（按码点）
char32_t last_cp(std::string_view text) {
    if (text.empty()) {
        return 0;
    }
    return at(text, length(text) - 1);
}

// Python: set(item).issubset(punctuation)
bool is_all_punct(std::string_view item, const std::vector<char32_t>& punct) {
    return gsv::utf8::all_in_set(item, punct);
}

// 用一组单码点分隔符切分（保留分隔符），对应 re.split("([...])", text)
std::vector<std::string> split_keep_delims(std::string_view text, const std::vector<char32_t>& delims) {
    std::vector<std::string> out;
    std::string current;
    for (std::size_t pos = 0; pos < text.size();) {
        const auto d = gsv::utf8::decode_at(text, pos);
        if (gsv::utf8::in_set(d.cp, delims)) {
            if (!current.empty()) {
                out.push_back(current);
                current.clear();
            }
            out.push_back(gsv::utf8::encode(d.cp));
        } else {
            gsv::utf8::append_codepoint(current, d.cp);
        }
        pos += d.bytes;
    }
    if (!current.empty()) {
        out.push_back(current);
    }
    return out;
}

// get_seg_method 的分发结果
using SegFn = std::vector<std::string> (*)(std::string_view);

std::vector<std::string> to_lines(const std::vector<std::string>& parts) { return parts; }

// ---- cut0..cut5 的"join 前"版本 ----
std::vector<std::string> cut0_parts(std::string_view inp) {
    if (!is_all_punct(inp, cutpunct_set())) {
        return {std::string(inp)};
    }
    return {};
}

std::vector<std::string> cut1_parts(std::string_view inp) {
    const std::string stripped = gsv::utf8::strip(inp, "\n");
    const auto inps = seg_split(stripped);
    // Python: split_idx = list(range(0, len(inps), 4)); split_idx[-1] = None
    //         for idx in range(len(split_idx) - 1): "".join(inps[split_idx[idx]:split_idx[idx+1]])
    // 即"最后一段吞掉剩余所有 piece"，不是每 4 句切一刀。
    std::vector<std::size_t> idx;
    for (std::size_t i = 0; i < inps.size(); i += 4) {
        idx.push_back(i);
    }
    std::vector<std::string> opts;
    if (idx.size() > 1) {
        for (std::size_t k = 0; k + 1 < idx.size(); ++k) {
            const std::size_t begin = idx[k];
            const std::size_t end = (k + 2 == idx.size()) ? inps.size() : idx[k + 1];
            std::string joined;
            for (std::size_t j = begin; j < end; ++j) {
                joined += inps[j];
            }
            opts.push_back(std::move(joined));
        }
    } else {
        opts.push_back(stripped);
    }
    std::vector<std::string> filtered;
    for (auto& s : opts) {
        if (!is_all_punct(s, cutpunct_set())) {
            filtered.push_back(std::move(s));
        }
    }
    return filtered;
}

std::vector<std::string> cut2_parts(std::string_view inp) {
    const std::string stripped = gsv::utf8::strip(inp, "\n");
    const auto inps = seg_split(stripped);
    if (inps.size() < 2) {
        return {stripped};
    }
    std::vector<std::string> opts;
    std::size_t summ = 0;
    std::string tmp_str;
    for (const auto& s : inps) {
        summ += length(s);
        tmp_str += s;
        if (summ > 50) {
            summ = 0;
            opts.push_back(tmp_str);
            tmp_str.clear();
        }
    }
    if (!tmp_str.empty()) {
        opts.push_back(tmp_str);
    }
    if (opts.size() > 1 && length(opts.back()) < 50) {
        opts[opts.size() - 2] += opts.back();
        opts.pop_back();
    }
    std::vector<std::string> filtered;
    for (auto& s : opts) {
        if (!is_all_punct(s, cutpunct_set())) {
            filtered.push_back(std::move(s));
        }
    }
    return filtered;
}

std::vector<std::string> cut3_parts(std::string_view inp) {
    const std::string stripped = gsv::utf8::strip(inp, "\n");
    const std::string trim = gsv::utf8::strip(stripped, "。");
    std::vector<std::string> opts;
    for (const auto& s : split_keep_delims(trim, make_set("。"))) {
        if (s == "。") {
            continue;  // Python 的 split 不保留分隔符；"。" 单独出现时是空段
        }
        if (!is_all_punct(s, cutpunct_set())) {
            opts.push_back(s);
        }
    }
    return opts;
}

std::vector<std::string> cut4_parts(std::string_view inp) {
    const std::string stripped = gsv::utf8::strip(inp, "\n");
    const std::string trim = gsv::utf8::strip(stripped, ".");
    const auto cps = to_codepoints(trim);
    std::vector<std::string> opts;
    std::string current;
    for (std::size_t i = 0; i < cps.size(); ++i) {
        const char32_t cp = cps[i];
        if (cp == U'.') {
            const bool prev_digit = i > 0 && gsv::utf8::is_ascii_digit(cps[i - 1]);
            const bool next_digit = i + 1 < cps.size() && gsv::utf8::is_ascii_digit(cps[i + 1]);
            if (!prev_digit && !next_digit) {
                opts.push_back(current);
                current.clear();
                continue;
            }
        }
        gsv::utf8::append_codepoint(current, cp);
    }
    opts.push_back(current);
    std::vector<std::string> filtered;
    for (auto& s : opts) {
        if (!is_all_punct(s, cutpunct_set())) {
            filtered.push_back(std::move(s));
        }
    }
    return filtered;
}

std::vector<std::string> cut5_parts(std::string_view inp) {
    const std::string stripped = gsv::utf8::strip(inp, "\n");
    const auto punds = make_set(",.\x3b?!\xe3\x80\x81\xef\xbc\x8c\xe3\x80\x82\xef\xbc\x9f\xef\xbc\x81\xef\xbc\x9a\xe2\x80\xa6");
    std::vector<std::string> mergeitems;
    std::string items;
    const auto cps = to_codepoints(stripped);
    for (std::size_t i = 0; i < cps.size(); ++i) {
        const char32_t cp = cps[i];
        if (gsv::utf8::in_set(cp, punds)) {
            if (cp == U'.' && i > 0 && i < cps.size() - 1 && gsv::utf8::is_ascii_digit(cps[i - 1]) &&
                gsv::utf8::is_ascii_digit(cps[i + 1])) {
                gsv::utf8::append_codepoint(items, cp);
            } else {
                gsv::utf8::append_codepoint(items, cp);
                mergeitems.push_back(items);
                items.clear();
            }
        } else {
            gsv::utf8::append_codepoint(items, cp);
        }
    }
    if (!items.empty()) {
        mergeitems.push_back(items);
    }
    std::vector<std::string> filtered;
    for (auto& s : mergeitems) {
        if (!is_all_punct(s, punds)) {
            filtered.push_back(std::move(s));
        }
    }
    return filtered;
}

SegFn resolve_method(std::string_view method) {
    if (method == "cut0") return nullptr;  // 单独处理（返回值语义特殊）
    if (method == "cut1") return +cut1_parts;
    if (method == "cut2") return +cut2_parts;
    if (method == "cut3") return +cut3_parts;
    if (method == "cut4") return +cut4_parts;
    if (method == "cut5") return +cut5_parts;
    throw std::invalid_argument("unknown text_split_method: " + std::string(method));
}

std::vector<std::string> apply_method(std::string_view text, std::string_view method) {
    if (method == "cut0") {
        const auto parts = cut0_parts(text);
        return parts;
    }
    return resolve_method(method)(text);
}

std::string join_lines(const std::vector<std::string>& parts) {
    std::string out;
    for (std::size_t i = 0; i < parts.size(); ++i) {
        if (i) out.push_back('\n');
        out += parts[i];
    }
    return out;
}

}  // namespace

const std::vector<char32_t>& splits_set() {
    static const std::vector<char32_t> s = make_set("，。？！,.?!~:：—…");
    return s;
}

const std::vector<char32_t>& prepunct_set() {
    static const std::vector<char32_t> s = make_set("!?…,.-");
    return s;
}

const std::vector<char32_t>& cutpunct_set() {
    static const std::vector<char32_t> s = make_set("!?…,.- ");
    return s;
}

std::string replace_consecutive_punctuation(std::string_view text) {
    const auto& punct = prepunct_set();
    const auto cps = to_codepoints(text);
    std::vector<char32_t> out;
    out.reserve(cps.size());
    for (std::size_t i = 0; i < cps.size(); ++i) {
        if (gsv::utf8::in_set(cps[i], punct) && i + 1 < cps.size()) {
            // 连续的同一/不同标点折叠：跳过后续所有标点
            out.push_back(cps[i]);
            while (i + 1 < cps.size() && gsv::utf8::in_set(cps[i + 1], punct)) {
                ++i;
            }
        } else {
            out.push_back(cps[i]);
        }
    }
    return from_codepoints(out);
}

std::string get_first(std::string_view text) {
    const auto& splits = splits_set();
    std::string first;
    for (std::size_t pos = 0; pos < text.size();) {
        const auto d = gsv::utf8::decode_at(text, pos);
        if (gsv::utf8::in_set(d.cp, splits)) {
            break;
        }
        gsv::utf8::append_codepoint(first, d.cp);
        pos += d.bytes;
    }
    // strip() 去掉 ASCII 空白
    return gsv::utf8::strip(first, " \t\r\n");
}

std::vector<std::string> seg_split(std::string_view text) {
    // todo_text.replace("……", "。").replace("——", "，")
    auto cps = to_codepoints(text);
    std::vector<char32_t> replaced;
    replaced.reserve(cps.size());
    for (std::size_t i = 0; i < cps.size(); ++i) {
        if (i + 1 < cps.size() && cps[i] == 0x2026 && cps[i + 1] == 0x2026) {
            replaced.push_back(U'。');
            ++i;
        } else if (i + 1 < cps.size() && cps[i] == 0x2014 && cps[i + 1] == 0x2014) {
            replaced.push_back(U'，');
            ++i;
        } else {
            replaced.push_back(cps[i]);
        }
    }
    const auto& splits = splits_set();
    if (!replaced.empty() && !gsv::utf8::in_set(replaced.back(), splits)) {
        replaced.push_back(U'。');
    }
    std::vector<std::string> out;
    std::string current;
    for (const char32_t cp : replaced) {
        gsv::utf8::append_codepoint(current, cp);
        if (gsv::utf8::in_set(cp, splits)) {
            out.push_back(current);
            current.clear();
        }
    }
    if (!current.empty()) {
        out.push_back(current);  // 理论上不会发生（结尾一定有标点）
    }
    return out;
}

std::vector<std::string> seg_cut1(std::string_view text) { return cut1_parts(text); }

std::vector<std::string> seg_split_big_text(std::string_view text, std::size_t max_len) {
    const auto parts = split_keep_delims(text, splits_set());
    std::vector<std::string> result;
    std::string current;
    for (const auto& segment : parts) {
        if (length(current + segment) > max_len) {
            result.push_back(current);
            current = segment;
        } else {
            current += segment;
        }
    }
    if (!current.empty()) {
        result.push_back(current);
    }
    return result;
}

std::vector<std::string> merge_short_text_in_array(const std::vector<std::string>& texts, std::size_t threshold) {
    if (texts.size() < 2) {
        return texts;
    }
    std::vector<std::string> result;
    std::string text;
    for (const auto& ele : texts) {
        text += ele;
        if (length(text) >= threshold) {
            result.push_back(text);
            text.clear();
        }
    }
    if (!text.empty()) {
        if (result.empty()) {
            result.push_back(text);
        } else {
            result.back() += text;
        }
    }
    return result;
}

std::vector<std::string> preseg_split_text(std::string_view text, bool is_en, std::string_view method) {
    std::string work = gsv::utf8::strip(text, "\n");
    if (work.empty()) {
        return {};
    }
    const auto& splits = splits_set();
    if (!gsv::utf8::in_set(at(work, 0), splits) && length(get_first(work)) < 4) {
        work = (is_en ? "." : "。") + work;
    }
    std::string segmented = join_lines(apply_method(work, method));
    while (segmented.find("\n\n") != std::string::npos) {
        segmented.replace(segmented.find("\n\n"), 2, "\n");
    }
    // split("\n") + filter_text
    std::vector<std::string> lines;
    std::string current;
    for (char ch : segmented) {
        if (ch == '\n') {
            lines.push_back(current);
            current.clear();
        } else {
            current.push_back(ch);
        }
    }
    lines.push_back(current);
    bool all_empty = true;
    for (const auto& line : lines) {
        if (!(line.empty() || line == " " || line == "\n")) {
            all_empty = false;
            break;
        }
    }
    if (all_empty) {
        throw std::runtime_error("empty_text");
    }
    std::vector<std::string> kept;
    for (auto& line : lines) {
        if (line.empty() || line == " ") {
            continue;
        }
        kept.push_back(std::move(line));
    }
    auto merged = merge_short_text_in_array(kept, 5);
    std::vector<std::string> out;
    for (auto& text_piece : merged) {
        if (gsv::utf8::strip(text_piece, " \t\r\n").empty()) {
            continue;
        }
        if (!has_word_char(text_piece)) {
            continue;
        }
        const char32_t tail = last_cp(text_piece);
        if (!gsv::utf8::in_set(tail, splits)) {
            text_piece += (is_en ? "." : "。");
        }
        if (length(text_piece) > 510) {
            const auto pieces = seg_split_big_text(text_piece, 510);
            out.insert(out.end(), pieces.begin(), pieces.end());
        } else {
            out.push_back(std::move(text_piece));
        }
    }
    return out;
}

}  // namespace gsv::frontend
