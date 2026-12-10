// ============================================================================
// src/frontend/zh/zh_normalize.cpp —— 中文文本规范化（TextNormalizer 全链）实现
//
// 与 Python 的对应关系（GPT-SoVITS@6d51ffc）：
//   GPT_SoVITS/text/cleaner.py:21-82           clean_text / clean_special（仅 norm 部分）
//   GPT_SoVITS/text/chinese2.py:41-70,316-333  rep_map / replace_punctuation /
//                                              replace_consecutive_punctuation / text_normalize
//   GPT_SoVITS/text/zh_normalization/text_normlization.py:61-175
//                                              TextNormalizer（_split/_post_replace/normalize_sentence）
//   GPT_SoVITS/text/zh_normalization/{num,chronology,phonecode,quantifier}.py
//                                              各 RE_* 与 num2str
//
// 实现说明：
//   * Python re 的正则含 lookbehind、嵌套可选组回溯、“无边界子串替换”等语义，std::regex
//     （ECMAScript）既不支持 lookbehind，匹配/回溯语义也与 Python 有差异，因此这里按
//     out/models/frontend/zh/rules.json 记录的 pattern **逐条手写等价匹配器**。
//   * 所有文本处理基于 std::u32string（码点），与 Python str 的索引语义一致
//     （emoji 计 1 个字符，不会出现 UTF-16 代理对问题）。
//   * 正则替换语义 = Python re.sub：从左到右扫描，每个位置尝试匹配；命中则替换并跳过整段。
//
// 数据：data_dir/zh_norm.bin（GSVF，kind=3）。首次调用加载并按 data_dir 缓存。
// ============================================================================

#include "frontend/zh/zh_normalize.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iterator>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "frontend/data/gsvf.hpp"
#include "frontend/utf8.hpp"

namespace gsv::frontend {
namespace {

using U32 = std::u32string;
using U32View = std::u32string_view;

// ===========================================================================
// 1. 字符判定（Python 语义）
// ===========================================================================

// chinese2.replace_punctuation 过滤后的字符域：[^\u4e00-\u9fa5 + punctuation]
constexpr char32_t kCjkBasicFirst = U'\u4E00';
constexpr char32_t kCjkBasicLast = U'\u9FA5';

bool is_cjk_basic(char32_t c) noexcept { return c >= kCjkBasicFirst && c <= kCjkBasicLast; }

bool is_digit(char32_t c) noexcept { return c >= U'0' && c <= U'9'; }

bool is_one_to_nine(char32_t c) noexcept { return c >= U'1' && c <= U'9'; }

bool is_alpha(char32_t c) noexcept { return (c >= U'A' && c <= U'Z') || (c >= U'a' && c <= U'z'); }

// [⁰¹²³⁴⁵⁶⁷⁸⁹ˣʸⁿ]（num.py RE_POWER / RE_ASMD 的上标字符类）
bool is_superscript(char32_t c) noexcept {
    switch (c) {
        case U'\u2070':  // ⁰
        case U'\u00B9':  // ¹
        case U'\u00B2':  // ²
        case U'\u00B3':  // ³
        case U'\u2074':  // ⁴
        case U'\u2075':  // ⁵
        case U'\u2076':  // ⁶
        case U'\u2077':  // ⁷
        case U'\u2078':  // ⁸
        case U'\u2079':  // ⁹
        case U'\u02E3':  // ˣ
        case U'\u02B8':  // ʸ
        case U'\u207F':  // ⁿ
            return true;
        default:
            return false;
    }
}

// Python str.isspace()（str.strip() 的语义，用于 _split / phone2str 的 split()）
bool is_py_space(char32_t c) noexcept {
    switch (c) {
        case U'\t':
        case U'\n':
        case U'\v':
        case U'\f':
        case U'\r':
        case U'\x1C':
        case U'\x1D':
        case U'\x1E':
        case U'\x1F':
        case U' ':
        case U'\x85':
        case U'\xA0':
        case U'\u1680':
        case U'\u2028':
        case U'\u2029':
        case U'\u202F':
        case U'\u205F':
        case U'\u3000':
            return true;
        default:
            return c >= U'\u2000' && c <= U'\u200A';
    }
}

bool is_ri_hao(char32_t c) noexcept { return c == U'日' || c == U'号'; }

// RE_RANGE 的前后瞻集合 [\d\+\-\×÷=]
bool is_range_boundary(char32_t c) noexcept {
    return is_digit(c) || c == U'+' || c == U'-' || c == U'×' || c == U'÷' || c == U'=';
}

// ===========================================================================
// 2. UTF-8 <-> u32string 与字符串工具
// ===========================================================================

U32 to_u32(std::string_view text) {
    const std::vector<char32_t> cps = utf8::to_codepoints(text);
    return U32(cps.begin(), cps.end());
}

std::string to_utf8(const U32& text) {
    std::string out;
    out.reserve(text.size() * 3);
    for (const char32_t c : text) {
        utf8::append_codepoint(out, c);
    }
    return out;
}

bool prefix_of(const U32& text, std::size_t pos, U32View needle) noexcept {
    if (pos > text.size() || needle.size() > text.size() - pos) {
        return false;
    }
    return text.compare(pos, needle.size(), needle.data(), needle.size()) == 0;
}

bool contains_sub(const U32& text, U32View needle) noexcept {
    return !needle.empty() && text.find(needle) != U32::npos;
}

// Python str.replace(from, to)（全部替换；from 非空）
U32 replace_all(const U32& text, U32View from, U32View to) {
    if (from.empty()) {
        return text;
    }
    U32 out;
    out.reserve(text.size());
    std::size_t pos = 0;
    while (pos < text.size()) {
        if (prefix_of(text, pos, from)) {
            out.append(to);
            pos += from.size();
        } else {
            out.push_back(text[pos]);
            ++pos;
        }
    }
    return out;
}

std::size_t digit_run(const U32& text, std::size_t pos) noexcept {
    std::size_t n = 0;
    while (pos + n < text.size() && is_digit(text[pos + n])) {
        ++n;
    }
    return n;
}

// Python str.strip()（无参）
U32 py_strip(const U32& text) {
    std::size_t begin = 0;
    std::size_t end = text.size();
    while (begin < end && is_py_space(text[begin])) {
        ++begin;
    }
    while (end > begin && is_py_space(text[end - 1])) {
        --end;
    }
    return text.substr(begin, end - begin);
}

// ===========================================================================
// 3. 代码内常量（与 Python 源码逐字对应；这些不在 zh_norm.bin 数据文件里）
// ===========================================================================

// TextNormalizer.SENTENCE_SPLITOR = r"([：、，；。？！,;?!][”’]?)"
constexpr U32View kSplitterChars = U"：、，；。？！,;?!";
constexpr U32View kSplitterClosingQuotes = U"”’";

// _split 的 re.sub(r"[——《》【】<>{}()（）#&@“”^_|\\]", "", text)
constexpr U32View kSplitRemoveChars = U"——《》【】<>{}()（）#&@“”^_|\\";

// _post_replace 末尾的 re.sub(r"[-——《》【】<=>{}()（）#&@“”^_|\\]", "", sentence)
constexpr U32View kPostRemoveChars = U"-——《》【】<=>{}()（）#&@“”^_|\\";

// text.symbols.punctuation（v5 的 chinese2 仍从 text.symbols 引入）
constexpr U32View kPunctuationChars = U"!?…,.-";

// num.py：RE_TO_RANGE 的单位有序备选（顺序敏感：cm2 先于 cm，m 先于 mm 等）
constexpr U32View kToRangeUnits[] = {U"%",  U"°C", U"℃", U"度", U"摄氏度", U"cm2", U"cm²",
                                     U"cm3", U"cm³", U"cm", U"db", U"ds",    U"kg",  U"km",
                                     U"m2", U"m²",  U"m³", U"m3", U"ml",    U"m",   U"mm",
                                     U"s"};

// quantifier.py：RE_TEMPERATURE 的单位有序备选
constexpr U32View kTemperatureUnits[] = {U"°C", U"℃", U"度", U"摄氏度"};

// num.py 的 COM_QUANTIFIERS（RE_POSITIVE_QUANTIFIERS 的量词备选串，逐字复制）
constexpr U32View kComQuantifiers = U"(处|台|架|枚|趟|幅|平|方|堵|间|床|株|批|项|例|列|篇|栋|注|亩|封|艘|把|目|套|段|人|所|朵|匹|张|座|回|场|尾|条|个|首|阙|阵|网|炮|顶|丘|棵|只|支|袭|辆|挑|担|颗|壳|窠|曲|墙|群|腔|砣|座|客|贯|扎|捆|刀|令|打|手|罗|坡|山|岭|江|溪|钟|队|单|双|对|出|口|头|脚|板|跳|枝|件|贴|针|线|管|名|位|身|堂|课|本|页|家|户|层|丝|毫|厘|分|钱|两|斤|担|铢|石|钧|锱|忽|(千|毫|微)克|毫|厘|(公)分|分|寸|尺|丈|里|寻|常|铺|程|(千|分|厘|毫|微)米|米|撮|勺|合|升|斗|石|盘|碗|碟|叠|桶|笼|盆|盒|杯|钟|斛|锅|簋|篮|盘|桶|罐|瓶|壶|卮|盏|箩|箱|煲|啖|袋|钵|年|月|日|季|刻|时|周|天|秒|分|小时|旬|纪|岁|世|更|夜|春|夏|秋|冬|代|伏|辈|丸|泡|粒|颗|幢|堆|条|根|支|道|面|片|张|颗|块|元|(亿|千万|百万|万|千|百)|(亿|千万|百万|万|千|百|美|)元|(亿|千万|百万|万|千|百|十|)吨|(亿|千万|百万|万|千|百|)块|角|毛|分)";

// ===========================================================================
// 4. COM_QUANTIFIERS 解析（alternation；term = 字面字符序列 / 嵌套组）
// ===========================================================================

struct QuantNode {
    bool is_group = false;
    char32_t ch = 0;                           // is_group==false 时的字面字符
    std::vector<std::vector<QuantNode>> alts;  // is_group==true 时的子备选
};

using QuantTerm = std::vector<QuantNode>;
using Quantifier = std::vector<QuantTerm>;

class QuantParser {
public:
    explicit QuantParser(U32View source) : source_(source) {}

    Quantifier parse() {
        Quantifier result;
        while (index_ < source_.size()) {
            result.push_back(parse_term());
            if (index_ < source_.size() && source_[index_] == U'|') {
                ++index_;
                continue;
            }
            break;
        }
        return result;
    }

private:
    QuantTerm parse_term() {
        QuantTerm term;
        while (index_ < source_.size() && source_[index_] != U'|' && source_[index_] != U')') {
            if (source_[index_] == U'(') {
                ++index_;
                QuantNode node;
                node.is_group = true;
                while (index_ < source_.size()) {
                    node.alts.push_back(parse_term());
                    if (index_ < source_.size() && source_[index_] == U'|') {
                        ++index_;
                        continue;
                    }
                    break;
                }
                if (index_ < source_.size() && source_[index_] == U')') {
                    ++index_;
                }
                term.push_back(std::move(node));
            } else {
                QuantNode node;
                node.ch = source_[index_];
                ++index_;
                term.push_back(std::move(node));
            }
        }
        return term;
    }

    U32View source_;
    std::size_t index_ = 0;
};

// 顺序匹配 term 序列；嵌套组带回溯（如 "(千|毫|微)米" 的 千 失败后试 毫）
bool match_quant_terms(const QuantTerm& terms, std::size_t term_index, const U32& text,
                       std::size_t pos, std::size_t* end) {
    if (term_index == terms.size()) {
        *end = pos;
        return true;
    }
    const QuantNode& node = terms[term_index];
    if (!node.is_group) {
        if (pos >= text.size() || text[pos] != node.ch) {
            return false;
        }
        return match_quant_terms(terms, term_index + 1, text, pos + 1, end);
    }
    for (const QuantTerm& alt : node.alts) {
        std::size_t middle = pos;
        if (match_quant_terms(alt, 0, text, pos, &middle) &&
            match_quant_terms(terms, term_index + 1, text, middle, end)) {
            return true;
        }
    }
    return false;
}

bool match_quantifier(const Quantifier& quantifier, const U32& text, std::size_t pos,
                      std::size_t* end) {
    for (const QuantTerm& alt : quantifier) {
        if (match_quant_terms(alt, 0, text, pos, end)) {
            return true;
        }
    }
    return false;
}

// 计算 term 序列“可能的首个字符集合”，以及该序列是否可为空（nullable）
void quant_node_first(const QuantNode& node, std::vector<char32_t>* chars, bool* nullable);

void quant_term_first(const QuantTerm& terms, std::vector<char32_t>* chars, bool* nullable) {
    chars->clear();
    *nullable = true;
    for (const QuantNode& node : terms) {
        std::vector<char32_t> sub;
        bool sub_nullable = false;
        quant_node_first(node, &sub, &sub_nullable);
        for (const char32_t ch : sub) {
            if (std::find(chars->begin(), chars->end(), ch) == chars->end()) {
                chars->push_back(ch);
            }
        }
        if (!sub_nullable) {
            *nullable = false;
            break;
        }
    }
}

void quant_node_first(const QuantNode& node, std::vector<char32_t>* chars, bool* nullable) {
    if (!node.is_group) {
        chars->clear();
        chars->push_back(node.ch);
        *nullable = false;
        return;
    }
    chars->clear();
    *nullable = false;
    for (const QuantTerm& alt : node.alts) {
        std::vector<char32_t> sub;
        bool sub_nullable = false;
        quant_term_first(alt, &sub, &sub_nullable);
        for (const char32_t ch : sub) {
            if (std::find(chars->begin(), chars->end(), ch) == chars->end()) {
                chars->push_back(ch);
            }
        }
        if (sub_nullable) {
            *nullable = true;
        }
    }
}

// COM_QUANTIFIERS 的首字符分发表：每个备选按其“可能首字符集合”入桶（保持原始顺序）。
// 语义与逐个尝试完全一致（能匹配的备选必然在同字符桶内且桶内保持原序）。
struct QuantDispatch {
    std::unordered_map<char32_t, std::vector<const QuantTerm*>> by_first;
    bool usable = false;
};

QuantDispatch build_quant_dispatch(const Quantifier& quantifier) {
    QuantDispatch dispatch;
    dispatch.usable = true;
    for (const QuantTerm& alt : quantifier) {
        std::vector<char32_t> chars;
        bool nullable = false;
        quant_term_first(alt, &chars, &nullable);
        if (nullable || chars.empty()) {
            dispatch.usable = false;  // 有可空备选时顺序敏感，退回通用路径
            return dispatch;
        }
        for (const char32_t ch : chars) {
            dispatch.by_first[ch].push_back(&alt);
        }
    }
    return dispatch;
}

// ===========================================================================
// 5. 数据（zh_norm.bin）与缓存
// ===========================================================================

struct ZhNormTables {
    std::unordered_map<char32_t, char32_t> t2s;  // 繁体 -> 简体（char_convert.t2s_dict）
    std::unordered_map<char32_t, char32_t> f2h;  // 全角 -> 半角（letters + digits + space）

    U32 digits[10];  // 零..九
    char32_t digit_cp[10] = {};

    struct Unit {
        int power = 0;
        char32_t cp = 0;
    };
    std::vector<Unit> units;  // UNITS 插入序：1,2,3,4,8
    char32_t cp_shi = 0;      // 十（verbalize_cardinal 的 "一十*" 缩写判断用）
    char32_t cp_yi = 0;       // 一

    struct Pair {
        U32 from;
        U32 to;
    };
    std::vector<Pair> measure;  // measure_dict 插入序（replace_measure 按此序做子串替换）
    std::vector<Pair> post;     // _post_replace 顺序
    std::vector<Pair> rep;      // rep_map 插入序
    std::vector<U32> special;   // ["￥", "^"]

    // t2s 与 F2H 组合后的单次查表映射（逐字符等价于 t2s -> letters -> digits -> space）
    std::unordered_map<char32_t, char32_t> char_convert;

    // rep_map 快速路径：单字符 key 用哈希表、多字符 key（"..."）走前缀匹配。
    // simple = true 表示没有“某多字符 key 的首字符也是单字符 key”的顺序冲突，
    // 此时 O(1) 查表与 Python 的 alternation 语义等价。
    struct RepFast {
        std::unordered_map<char32_t, U32> singles;
        std::vector<Pair> multis;
        bool simple = false;
    };
    RepFast rep_fast;

    // _post_replace 快速路径：全部 key 为单字符且 value 不含 key 字符时，可单趟映射
    std::unordered_map<char32_t, U32> post_map;
    bool post_simple = false;

    Quantifier quantifier;  // COM_QUANTIFIERS 解析结果
    QuantDispatch quant_dispatch;
};

std::optional<Error> make_data_error(std::string message) {
    return Error{"zh_norm_data", std::move(message), {}};
}

std::string path_text(const std::filesystem::path& path) {
    const std::u8string u8 = path.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

std::optional<Error> load_tables(const std::filesystem::path& path, ZhNormTables* out) {
    data::GsvfFile file;
    if (auto err = data::GsvfFile::open(path, &file)) {
        return err;
    }
    if (file.kind() != 3) {
        return make_data_error("zh_norm.bin kind != 3: " + path_text(path));
    }

    const auto u32s = [&file](std::string_view name) { return file.u32_span(file.section(name)); };
    const auto strs = [&file](std::string_view name) { return file.string_pool(name); };

    // 繁体 -> 简体（逐字符，char_convert.t2s_dict）
    {
        const auto from = u32s("t2s_from");
        const auto to = u32s("t2s_to");
        if (from.empty() || from.size() != to.size()) {
            return make_data_error("zh_norm.bin t2s_from/t2s_to size mismatch");
        }
        out->t2s.reserve(from.size() * 2);
        for (std::size_t i = 0; i < from.size(); ++i) {
            out->t2s.emplace(static_cast<char32_t>(from[i]), static_cast<char32_t>(to[i]));
        }
    }

    // 全角 -> 半角（normalize_sentence 只 apply letters/digits/space；punct 表未使用）
    {
        const auto add_translate = [&](std::string_view base) -> std::optional<Error> {
            const auto from = u32s(std::string(base) + "_f");
            const auto to = u32s(std::string(base) + "_t");
            if (from.empty() || from.size() != to.size()) {
                return make_data_error("zh_norm.bin " + std::string(base) + " size mismatch");
            }
            for (std::size_t i = 0; i < from.size(); ++i) {
                out->f2h.emplace(static_cast<char32_t>(from[i]), static_cast<char32_t>(to[i]));
            }
            return std::nullopt;
        };
        if (auto err = add_translate("f2h_letters")) {
            return err;
        }
        if (auto err = add_translate("f2h_digits")) {
            return err;
        }
        if (auto err = add_translate("f2h_space")) {
            return err;
        }
    }

    // t2s 与 F2H 组合成单次查表：out = f2h(t2s(c))
    {
        out->char_convert.reserve(out->t2s.size() + out->f2h.size());
        for (const auto& [from, to] : out->t2s) {
            const auto f2h = out->f2h.find(to);
            out->char_convert.emplace(from, f2h == out->f2h.end() ? to : f2h->second);
        }
        for (const auto& [from, to] : out->f2h) {
            if (out->t2s.find(from) == out->t2s.end()) {
                out->char_convert.emplace(from, to);
            }
        }
    }

    // 数字 / 单位
    {
        const auto digits = strs("digits");
        if (digits.size() != 10) {
            return make_data_error("zh_norm.bin digits count != 10");
        }
        for (std::size_t i = 0; i < 10; ++i) {
            out->digits[i] = to_u32(digits[i]);
            out->digit_cp[i] = out->digits[i].empty() ? 0 : out->digits[i][0];
        }
        out->cp_yi = out->digit_cp[1];

        const auto power = u32s("units_power");
        const auto cp = u32s("units_cp");
        if (power.empty() || power.size() != cp.size()) {
            return make_data_error("zh_norm.bin units size mismatch");
        }
        for (std::size_t i = 0; i < power.size(); ++i) {
            ZhNormTables::Unit unit;
            unit.power = static_cast<int>(power[i]);
            unit.cp = static_cast<char32_t>(cp[i]);
            out->units.push_back(unit);
            if (unit.power == 1) {
                out->cp_shi = unit.cp;
            }
        }
    }

    // measure / post_replace / rep_map 有序表 + special
    {
        const auto measure_from = strs("measure");
        const auto measure_to = strs("measure_val");
        if (measure_from.empty() || measure_from.size() != measure_to.size()) {
            return make_data_error("zh_norm.bin measure size mismatch");
        }
        for (std::size_t i = 0; i < measure_from.size(); ++i) {
            out->measure.push_back({to_u32(measure_from[i]), to_u32(measure_to[i])});
        }

        const auto post_from = u32s("post_from");
        const auto post_val = strs("post_val");
        if (post_from.empty() || post_from.size() != post_val.size()) {
            return make_data_error("zh_norm.bin post_from/post_val size mismatch");
        }
        for (std::size_t i = 0; i < post_from.size(); ++i) {
            out->post.push_back({U32(1, static_cast<char32_t>(post_from[i])), to_u32(post_val[i])});
        }

        const auto rep_from = strs("rep");
        const auto rep_val = strs("rep_val");
        if (rep_from.empty() || rep_from.size() != rep_val.size()) {
            return make_data_error("zh_norm.bin rep/rep_val size mismatch");
        }
        for (std::size_t i = 0; i < rep_from.size(); ++i) {
            out->rep.push_back({to_u32(rep_from[i]), to_u32(rep_val[i])});
        }

        // rep_map 快速路径（数据里 = 14 个单字符 + "..."）
        for (const ZhNormTables::Pair& item : out->rep) {
            if (item.from.size() == 1) {
                out->rep_fast.singles.emplace(item.from[0], item.to);
            } else {
                out->rep_fast.multis.push_back(item);
            }
        }
        out->rep_fast.simple = true;
        for (const ZhNormTables::Pair& multi : out->rep_fast.multis) {
            if (!multi.from.empty() &&
                out->rep_fast.singles.find(multi.from[0]) != out->rep_fast.singles.end()) {
                out->rep_fast.simple = false;
            }
        }

        // _post_replace 快速路径（单字符 key、value 互不包含）
        out->post_simple = !out->post.empty();
        for (const ZhNormTables::Pair& item : out->post) {
            if (item.from.size() != 1) {
                out->post_simple = false;
                break;
            }
            out->post_map.emplace(item.from[0], item.to);
        }
        if (out->post_simple) {
            for (const ZhNormTables::Pair& item : out->post) {
                for (const char32_t value_char : item.to) {
                    if (out->post_map.find(value_char) != out->post_map.end()) {
                        out->post_simple = false;
                        break;
                    }
                }
                if (!out->post_simple) {
                    break;
                }
            }
        }

        const auto special = strs("special");
        if (special.size() != 2) {
            return make_data_error("zh_norm.bin special count != 2");
        }
        for (const std::string_view item : special) {
            out->special.push_back(to_u32(item));
        }
    }

    out->quantifier = QuantParser(kComQuantifiers).parse();
    if (out->quantifier.empty()) {
        return make_data_error("COM_QUANTIFIERS parse result empty");
    }
    out->quant_dispatch = build_quant_dispatch(out->quantifier);
    return std::nullopt;
}

// 按 data_dir 缓存表：FrontendData::file() 不是 const 方法，而本模块契约拿的是
// const data::FrontendData&（frontend_types.hpp 只读），因此这里自建缓存。
struct TablesCache {
    std::mutex mutex;
    std::unordered_map<std::string, std::shared_ptr<const ZhNormTables>> map;
};

TablesCache& tables_cache() {
    static TablesCache cache;
    return cache;
}

// thread-local 快路径：同一个 FrontendData 对象连续调用时跳过路径构造/加锁/哈希查找
struct LastTables {
    const data::FrontendData* owner = nullptr;
    std::filesystem::path dir;
    std::shared_ptr<const ZhNormTables> tables;
};

LastTables& last_tables() {
    static thread_local LastTables last;
    return last;
}

std::optional<Error> get_tables(const data::FrontendData& data,
                                std::shared_ptr<const ZhNormTables>* out) {
    LastTables& last = last_tables();
    if (last.tables && last.owner == &data && last.dir == data.dir()) {
        *out = last.tables;
        return std::nullopt;
    }

    const std::filesystem::path path = data.dir() / "zh_norm.bin";
    const std::string key = path_text(path);
    std::shared_ptr<const ZhNormTables> tables;
    {
        std::lock_guard<std::mutex> lock(tables_cache().mutex);
        const auto it = tables_cache().map.find(key);
        if (it != tables_cache().map.end()) {
            tables = it->second;
        }
    }
    if (!tables) {
        auto loaded = std::make_shared<ZhNormTables>();
        if (auto err = load_tables(path, loaded.get())) {
            return err;
        }
        std::lock_guard<std::mutex> lock(tables_cache().mutex);
        auto it = tables_cache().map.find(key);
        if (it == tables_cache().map.end()) {
            it = tables_cache().map.emplace(key, std::move(loaded)).first;
        }
        tables = it->second;
    }

    last.owner = &data;
    last.dir = data.dir();
    last.tables = tables;
    *out = std::move(tables);
    return std::nullopt;
}

// ===========================================================================
// 6. 通用 re.sub 语义
// ===========================================================================

// matcher(text, pos, &end, &replacement)：
//   在 pos 处成功匹配 [pos, end) 时填 replacement 并返回 true，否则返回 false。
template <class Matcher>
U32 re_sub(const U32& text, Matcher&& matcher) {
    U32 out;
    out.reserve(text.size());
    std::size_t pos = 0;
    while (pos < text.size()) {
        std::size_t end = 0;
        U32 replacement;
        if (matcher(text, pos, &end, &replacement) && end > pos) {
            out += replacement;
            pos = end;
        } else {
            out.push_back(text[pos]);
            ++pos;
        }
    }
    return out;
}

// RE_TO_RANGE / RE_RANGE 的数字备选：((-?)((\d+)(\.\d+)?)|(\.(\d+)))
// 返回候选结束位置个数（按 Python 备选顺序：先“整数/小数”，再“纯小数”）
std::size_t collect_number_alts(const U32& text, std::size_t pos, std::size_t* ends) {
    std::size_t count = 0;
    {
        std::size_t q = pos;
        if (q < text.size() && text[q] == U'-') {
            ++q;
        }
        if (q < text.size() && is_digit(text[q])) {
            ++q;
            while (q < text.size() && is_digit(text[q])) {
                ++q;
            }
            if (q + 1 < text.size() && text[q] == U'.' && is_digit(text[q + 1])) {
                ++q;
                while (q < text.size() && is_digit(text[q])) {
                    ++q;
                }
            }
            ends[count++] = q;
        }
    }
    if (pos + 1 < text.size() && text[pos] == U'.' && is_digit(text[pos + 1])) {
        std::size_t q = pos + 1;
        while (q < text.size() && is_digit(text[q])) {
            ++q;
        }
        ends[count++] = q;
    }
    return count;
}

// ===========================================================================
// 7. 规范化器（声明）
// ===========================================================================

// 时间片段（chronology.RE_TIME / RE_TIME_RANGE）
struct TimePart {
    std::size_t end = 0;
    U32 hour;
    U32 minute;
    bool has_second = false;
    U32 second;
};

class Normalizer {
public:
    explicit Normalizer(const ZhNormTables& tables) : tables_(tables) {}

    // chinese2.text_normalize：分句 -> 逐句 normalize_sentence + replace_punctuation
    // -> 拼接 -> replace_consecutive_punctuation
    U32 text_normalize(const U32& text) const;
    U32 cantonese_text_normalize(const U32& text) const;

private:
    const ZhNormTables& tables_;

    // ---- 汉字数字（num.py）----
    U32 num2str(const U32& value) const;
    U32 verbalize_cardinal(const U32& value) const;
    U32 get_value(const U32& value_string, bool use_zero) const;
    U32 verbalize_digit(const U32& value, bool alt_one) const;
    U32 time_num2str(const U32& value) const;

    // ---- 句子切分 ----
    std::vector<U32> split_sentences(const U32& text) const;
    U32 normalize_sentence(const U32& sentence) const;
    U32 apply_char_convert(const U32& sentence) const;

    // ---- 逐条正则替换（顺序与 normalize_sentence 一致，见 .hpp 顶部注释）----
    U32 sub_date(const U32& text) const;
    U32 sub_date2(const U32& text) const;
    U32 sub_time_range(const U32& text) const;
    U32 sub_time(const U32& text) const;
    U32 sub_to_range(const U32& text) const;
    U32 sub_temperature(const U32& text) const;
    U32 replace_measure(const U32& text) const;
    U32 sub_asmd(const U32& text) const;
    U32 sub_power(const U32& text) const;
    U32 sub_frac(const U32& text) const;
    U32 sub_percentage(const U32& text) const;
    U32 sub_mobile(const U32& text) const;
    U32 sub_telephone(const U32& text) const;
    U32 sub_national_uniform(const U32& text) const;
    U32 sub_range(const U32& text) const;
    U32 sub_integer(const U32& text) const;
    U32 sub_version(const U32& text) const;
    U32 sub_decimal(const U32& text) const;
    U32 sub_positive_quantifier(const U32& text) const;
    U32 sub_default_num(const U32& text) const;
    U32 sub_number(const U32& text) const;
    U32 post_replace(const U32& sentence) const;
    U32 replace_punctuation(const U32& sentence) const;
    U32 replace_consecutive_punctuation(const U32& text) const;

    // ---- 辅助 ----
    U32 phone2str(const U32& phone, bool mobile) const;
    U32 number_sub(const U32& text) const;  // RE_NUMBER.sub(replace_number)，RE_RANGE 内层用
    U32 format_time(const TimePart& part, bool is_range, const TimePart* part2) const;
};

bool match_time_part(const U32& text, std::size_t pos, TimePart* out) {
    std::size_t p = pos;
    // ([0-1]?[0-9]|2[0-3])  —— 三个备选都要求小时后面紧跟 ':'
    bool hour_ok = false;
    if (p + 1 < text.size() && (text[p] == U'0' || text[p] == U'1') && is_digit(text[p + 1])) {
        if (p + 2 < text.size() && text[p + 2] == U':') {
            out->hour = text.substr(p, 2);
            p += 3;  // 跳过两位数小时 + ':'
            hour_ok = true;
        }
    } else if (is_digit(text[p]) && p + 1 < text.size() && text[p + 1] == U':') {
        out->hour = text.substr(p, 1);
        p += 2;  // 跳过一位数小时 + ':'
        hour_ok = true;
    }
    if (!hour_ok && p + 2 < text.size() && text[p] == U'2' && text[p + 1] >= U'0' &&
        text[p + 1] <= U'3' && text[p + 2] == U':') {
        out->hour = text.substr(p, 2);
        p += 3;  // 跳过两位数小时 + ':'
        hour_ok = true;
    }
    if (!hour_ok) {
        return false;
    }
    // ([0-5][0-9])
    if (p + 1 >= text.size() || text[p] < U'0' || text[p] > U'5' || !is_digit(text[p + 1])) {
        return false;
    }
    out->minute = text.substr(p, 2);
    p += 2;
    // (:([0-5][0-9]))?
    if (p + 2 < text.size() && text[p] == U':' && text[p + 1] >= U'0' && text[p + 1] <= U'5' &&
        is_digit(text[p + 2])) {
        out->second = text.substr(p + 1, 2);
        out->has_second = true;
        p += 3;
    } else {
        out->second.clear();
        out->has_second = false;
    }
    out->end = p;
    return true;
}

// ===========================================================================
// 8. 规范化器（实现）：汉字数字
// ===========================================================================

U32 Normalizer::verbalize_digit(const U32& value, bool alt_one) const {
    U32 out;
    out.reserve(value.size());
    for (const char32_t c : value) {
        const std::size_t index = static_cast<std::size_t>(c - U'0');
        out += tables_.digits[index < 10 ? index : 0];
    }
    if (alt_one) {
        out = replace_all(out, U"一", U"幺");
    }
    return out;
}

// _get_value（num.py:277-290）：递归拆 万/亿，中间插入单位字
U32 Normalizer::get_value(const U32& value_string, bool use_zero) const {
    std::size_t lead = 0;
    while (lead < value_string.size() && value_string[lead] == U'0') {
        ++lead;
    }
    const std::size_t stripped_len = value_string.size() - lead;
    if (stripped_len == 0) {
        return U32();
    }
    if (stripped_len == 1) {
        const std::size_t index = static_cast<std::size_t>(value_string.back() - U'0');
        const U32& digit = tables_.digits[index < 10 ? index : 0];
        if (use_zero && stripped_len < value_string.size()) {
            U32 out = tables_.digits[0];
            out += digit;
            return out;
        }
        return digit;
    }
    int largest_power = 0;
    char32_t unit_cp = 0;
    for (auto it = tables_.units.rbegin(); it != tables_.units.rend(); ++it) {
        if (static_cast<std::size_t>(it->power) < stripped_len) {
            largest_power = it->power;
            unit_cp = it->cp;
            break;
        }
    }
    const std::size_t unit_len = static_cast<std::size_t>(largest_power);
    const U32 first_part = value_string.substr(0, value_string.size() - unit_len);
    const U32 second_part = value_string.substr(value_string.size() - unit_len);
    U32 out = get_value(first_part, true);
    out.push_back(unit_cp);
    out += get_value(second_part, true);
    return out;
}

// verbalize_cardinal（num.py:293-306）：lstrip('0')；全零->零；"一十*" 缩写为 "十*"
U32 Normalizer::verbalize_cardinal(const U32& value) const {
    if (value.empty()) {
        return U32();
    }
    std::size_t lead = 0;
    while (lead < value.size() && value[lead] == U'0') {
        ++lead;
    }
    if (lead == value.size()) {
        return tables_.digits[0];
    }
    U32 result = get_value(value.substr(lead), true);
    if (result.size() >= 2 && result[0] == tables_.cp_yi && result[1] == tables_.cp_shi) {
        result.erase(0, 1);
    }
    return result;
}

// num2str（num.py:317-339）：整数 verbalize_cardinal + 小数处理
U32 Normalizer::num2str(const U32& value_string) const {
    const std::size_t dot = value_string.find(U'.');
    U32 integer;
    U32 decimal;
    if (dot == U32::npos) {
        integer = value_string;
    } else {
        integer = value_string.substr(0, dot);
        decimal = value_string.substr(dot + 1);
    }

    U32 result = verbalize_cardinal(integer);

    // if decimal.endswith("0"): decimal = decimal.rstrip("0") + "0" else: decimal.rstrip("0")
    std::size_t keep = decimal.size();
    while (keep > 0 && decimal[keep - 1] == U'0') {
        --keep;
    }
    if (keep < decimal.size()) {
        decimal = decimal.substr(0, keep);
        decimal.push_back(U'0');  // 保留一个尾随 0
    }

    if (!decimal.empty()) {
        if (result.empty()) {
            result = tables_.digits[0];
        }
        result += U"点";
        result += verbalize_digit(decimal, false);
    }
    return result;
}

// chronology._time_num2str：lstrip('0') 后 num2str；原串以 0 开头则前置“零”
U32 Normalizer::time_num2str(const U32& value) const {
    std::size_t lead = 0;
    while (lead < value.size() && value[lead] == U'0') {
        ++lead;
    }
    U32 result = num2str(value.substr(lead));
    if (!value.empty() && value[0] == U'0') {
        result.insert(0, tables_.digits[0]);
    }
    return result;
}

// ===========================================================================
// 9. 规范化器（实现）：句子切分与字符转换
// ===========================================================================

std::vector<U32> Normalizer::split_sentences(const U32& text) const {
    U32 filtered;
    filtered.reserve(text.size());
    // lang=="zh"：text.replace(" ", "") 去掉所有半角空格
    for (const char32_t c : text) {
        if (c != U' ') {
            filtered.push_back(c);
        }
    }
    // re.sub(r"[——《》【】<>{}()（）#&@“”^_|\\]", "", text)
    {
        U32 removed;
        removed.reserve(filtered.size());
        for (const char32_t c : filtered) {
            if (kSplitRemoveChars.find(c) == U32View::npos) {
                removed.push_back(c);
            }
        }
        filtered.swap(removed);
    }
    // SENTENCE_SPLITOR.sub(r"\1\n")：标点（+可选收尾引号）后插入 \n
    U32 marked;
    marked.reserve(filtered.size() + 8);
    for (std::size_t i = 0; i < filtered.size(); ++i) {
        const char32_t c = filtered[i];
        marked.push_back(c);
        if (kSplitterChars.find(c) != U32View::npos) {
            if (i + 1 < filtered.size() &&
                kSplitterClosingQuotes.find(filtered[i + 1]) != U32View::npos) {
                marked.push_back(filtered[i + 1]);
                ++i;
            }
            marked.push_back(U'\n');
        }
    }
    // text.strip()；re.split(r"\n+", text)；每句再 strip()
    const U32 trimmed = py_strip(marked);
    std::vector<U32> sentences;
    if (trimmed.empty()) {
        sentences.push_back(U32());  // Python: re.split(r"\n+", "") == [""]
        return sentences;
    }
    std::size_t start = 0;
    for (std::size_t i = 0; i < trimmed.size();) {
        if (trimmed[i] == U'\n') {
            sentences.push_back(py_strip(trimmed.substr(start, i - start)));
            while (i < trimmed.size() && trimmed[i] == U'\n') {
                ++i;
            }
            start = i;
        } else {
            ++i;
        }
    }
    sentences.push_back(py_strip(trimmed.substr(start)));
    return sentences;
}

// tranditional_to_simplified + translate(F2H_ASCII_LETTERS/F2H_DIGITS/F2H_SPACE)
U32 Normalizer::apply_char_convert(const U32& sentence) const {
    U32 out;
    out.reserve(sentence.size());
    for (const char32_t c : sentence) {
        const auto it = tables_.char_convert.find(c);
        out.push_back(it == tables_.char_convert.end() ? c : it->second);
    }
    return out;
}

// ===========================================================================
// 10. 规范化器（实现）：RE_DATE / RE_DATE2 / RE_TIME / RE_TO_RANGE
// ===========================================================================

U32 Normalizer::sub_date(const U32& text) const {
    return re_sub(text, [this](const U32& t, std::size_t pos, std::size_t* end, U32* repl) {
        const std::size_t year_digits = digit_run(t, pos);
        std::size_t year_len = 0;
        if (year_digits >= 4) {
            if (pos + 4 >= t.size() || t[pos + 4] != U'年') {
                return false;
            }
            year_len = 4;
        } else if (year_digits >= 2) {
            if (pos + 2 >= t.size() || t[pos + 2] != U'年') {
                return false;
            }
            year_len = 2;
        } else {
            return false;
        }
        std::size_t p = pos + year_len + 1;  // 跳过“年”

        // ((0?[1-9]|1[0-2])月)?
        U32 month;
        if (p + 2 < t.size() && t[p] == U'0' && is_one_to_nine(t[p + 1]) && t[p + 2] == U'月') {
            month.assign(1, t[p + 1]);
            p += 3;
        } else if (p + 1 < t.size() && is_one_to_nine(t[p]) && t[p + 1] == U'月') {
            month.assign(1, t[p]);
            p += 2;
        } else if (p + 2 < t.size() && t[p] == U'1' && t[p + 1] >= U'0' && t[p + 1] <= U'2' &&
                   t[p + 2] == U'月') {
            month = t.substr(p, 2);
            p += 3;
        }

        // (((0?[1-9])|((1|2)[0-9])|30|31)([日号]))?
        U32 day;
        char32_t day_char = 0;
        if (p + 2 < t.size() && t[p] == U'0' && is_one_to_nine(t[p + 1]) && is_ri_hao(t[p + 2])) {
            day.assign(1, t[p + 1]);
            day_char = t[p + 2];
            p += 3;
        } else if (p + 1 < t.size() && is_one_to_nine(t[p]) && is_ri_hao(t[p + 1])) {
            day.assign(1, t[p]);
            day_char = t[p + 1];
            p += 2;
        } else if (p + 2 < t.size() && (t[p] == U'1' || t[p] == U'2') && is_digit(t[p + 1]) &&
                   is_ri_hao(t[p + 2])) {
            day = t.substr(p, 2);
            day_char = t[p + 2];
            p += 3;
        } else if (p + 2 < t.size() && t[p] == U'3' &&
                   (t[p + 1] == U'0' || t[p + 1] == U'1') && is_ri_hao(t[p + 2])) {
            day = t.substr(p, 2);
            day_char = t[p + 2];
            p += 3;
        }

        U32 out = verbalize_digit(t.substr(pos, year_len), false);
        out += U"年";
        if (!month.empty()) {
            out += verbalize_cardinal(month);
            out += U"月";
        }
        if (!day.empty()) {
            out += verbalize_cardinal(day);
            out.push_back(day_char);
        }
        *end = p;
        *repl = std::move(out);
        return true;
    });
}

U32 Normalizer::sub_date2(const U32& text) const {
    return re_sub(text, [this](const U32& t, std::size_t pos, std::size_t* end, U32* repl) {
        if (digit_run(t, pos) < 4 || pos + 4 >= t.size()) {
            return false;
        }
        const char32_t sep = t[pos + 4];
        if (sep != U'-' && sep != U'/' && sep != U'.' && sep != U' ') {
            return false;
        }
        std::size_t p = pos + 5;
        // (0[1-9]|1[012])
        U32 month;
        if (p + 1 < t.size() && t[p] == U'0' && is_one_to_nine(t[p + 1])) {
            month = t.substr(p, 2);
            p += 2;
        } else if (p + 1 < t.size() && t[p] == U'1' && t[p + 1] >= U'0' && t[p + 1] <= U'2') {
            month = t.substr(p, 2);
            p += 2;
        } else {
            return false;
        }
        if (p >= t.size() || t[p] != sep) {
            return false;
        }
        ++p;
        // (0[1-9]|[12][0-9]|3[01])
        U32 day;
        if (p + 1 < t.size() && t[p] == U'0' && is_one_to_nine(t[p + 1])) {
            day = t.substr(p, 2);
            p += 2;
        } else if (p + 1 < t.size() && (t[p] == U'1' || t[p] == U'2') && is_digit(t[p + 1])) {
            day = t.substr(p, 2);
            p += 2;
        } else if (p + 1 < t.size() && t[p] == U'3' && (t[p + 1] == U'0' || t[p + 1] == U'1')) {
            day = t.substr(p, 2);
            p += 2;
        } else {
            return false;
        }
        U32 out = verbalize_digit(t.substr(pos, 4), false);
        out += U"年";
        out += verbalize_cardinal(month);
        out += U"月";
        out += verbalize_cardinal(day);
        out += U"日";
        *end = p;
        *repl = std::move(out);
        return true;
    });
}

// chronology.replace_time（照抄两处 Python 行为：
//   * 时间范围的“半”判断用第一段 minute（源码 bug）
//   * 分钟/秒为 00 时整段省略）
U32 Normalizer::format_time(const TimePart& part, bool is_range, const TimePart* part2) const {
    U32 out = num2str(part.hour);
    out += U"点";
    if (part.minute != U"00") {
        if (part.minute == U"30") {
            out += U"半";
        } else {
            out += time_num2str(part.minute);
            out += U"分";
        }
    }
    if (part.has_second && part.second != U"00") {
        out += time_num2str(part.second);
        out += U"秒";
    }
    if (is_range) {
        out += U"至";
        out += num2str(part2->hour);
        out += U"点";
        if (part2->minute != U"00") {
            if (part.minute == U"30") {  // Python 源码 bug：看的是第一段的分钟
                out += U"半";
            } else {
                out += time_num2str(part2->minute);
                out += U"分";
            }
        }
        if (part2->has_second && part2->second != U"00") {
            out += time_num2str(part2->second);
            out += U"秒";
        }
    }
    return out;
}

U32 Normalizer::sub_time_range(const U32& text) const {
    return re_sub(text, [this](const U32& t, std::size_t pos, std::size_t* end, U32* repl) {
        TimePart first;
        if (!match_time_part(t, pos, &first)) {
            return false;
        }
        if (first.end >= t.size() || (t[first.end] != U'~' && t[first.end] != U'-')) {
            return false;
        }
        TimePart second;
        if (!match_time_part(t, first.end + 1, &second)) {
            return false;
        }
        *end = second.end;
        *repl = format_time(first, true, &second);
        return true;
    });
}

U32 Normalizer::sub_time(const U32& text) const {
    return re_sub(text, [this](const U32& t, std::size_t pos, std::size_t* end, U32* repl) {
        TimePart part;
        if (!match_time_part(t, pos, &part)) {
            return false;
        }
        *end = part.end;
        *repl = format_time(part, false, nullptr);
        return true;
    });
}

// num.py RE_TO_RANGE：数字+单位 ~ 数字+单位，只把 "~" 换成 "至"（数字/单位原样保留，
// 后续 pass 再处理数字）。单位备选与数字备选都带回溯（如 "5mm" 里 m 失败后要试 mm）。
U32 Normalizer::sub_to_range(const U32& text) const {
    return re_sub(text, [](const U32& t, std::size_t pos, std::size_t* end, U32* repl) {
        std::size_t first_ends[2];
        const std::size_t first_count = collect_number_alts(t, pos, first_ends);
        for (std::size_t a = 0; a < first_count; ++a) {
            for (const U32View unit : kToRangeUnits) {
                if (!prefix_of(t, first_ends[a], unit)) {
                    continue;
                }
                const std::size_t after_unit = first_ends[a] + unit.size();
                if (after_unit >= t.size() || t[after_unit] != U'~') {
                    continue;
                }
                std::size_t second_ends[2];
                const std::size_t second_count =
                    collect_number_alts(t, after_unit + 1, second_ends);
                for (std::size_t b = 0; b < second_count; ++b) {
                    for (const U32View unit2 : kToRangeUnits) {
                        if (!prefix_of(t, second_ends[b], unit2)) {
                            continue;
                        }
                        const std::size_t match_end = second_ends[b] + unit2.size();
                        U32 out = t.substr(pos, after_unit - pos);
                        out += U"至";
                        out += t.substr(after_unit + 1, match_end - after_unit - 1);
                        *end = match_end;
                        *repl = std::move(out);
                        return true;
                    }
                }
            }
        }
        return false;
    });
}

// quantifier.py RE_TEMPERATURE / replace_temperature。
// 照抄 Python 行为：replace_temperature 里 unit = match.group(3)（小数部分），恒不等于
// "摄氏度"，所以单位永远读作“度”。
U32 Normalizer::sub_temperature(const U32& text) const {
    return re_sub(text, [this](const U32& t, std::size_t pos, std::size_t* end, U32* repl) {
        std::size_t p = pos;
        bool has_sign = false;
        if (p < t.size() && t[p] == U'-') {
            has_sign = true;
            ++p;
        }
        if (p >= t.size() || !is_digit(t[p])) {
            return false;
        }
        const std::size_t number_begin = p;
        while (p < t.size() && is_digit(t[p])) {
            ++p;
        }
        if (p + 1 < t.size() && t[p] == U'.' && is_digit(t[p + 1])) {
            ++p;
            while (p < t.size() && is_digit(t[p])) {
                ++p;
            }
        }
        const std::size_t number_end = p;
        bool unit_ok = false;
        for (const U32View unit : kTemperatureUnits) {
            if (prefix_of(t, p, unit)) {
                p += unit.size();
                unit_ok = true;
                break;
            }
        }
        if (!unit_ok) {
            return false;
        }
        U32 out;
        if (has_sign) {
            out += U"零下";
        }
        out += num2str(t.substr(number_begin, number_end - number_begin));
        out += U"度";
        *end = p;
        *repl = std::move(out);
        return true;
    });
}

// quantifier.replace_measure：无边界子串替换，按 measure_dict 插入顺序逐项 replace_all
U32 Normalizer::replace_measure(const U32& text) const {
    // measure_dict 的 17 个单位 key 全都含 ASCII 字母（cm2/cm²/db/ds/kg/km/m/ml/mm/s...），
    // 不含 ASCII 字母的句子不可能命中，直接短路（纯中文句子省掉 17 趟扫描）。
    bool has_ascii_alpha = false;
    for (const char32_t c : text) {
        if (is_alpha(c)) {
            has_ascii_alpha = true;
            break;
        }
    }
    if (!has_ascii_alpha) {
        return text;
    }
    U32 current = text;
    for (const ZhNormTables::Pair& item : tables_.measure) {
        if (contains_sub(current, item.from)) {
            current = replace_all(current, item.from, item.to);
        }
    }
    return current;
}

// num.py RE_ASMD 的操作数：((-?)((\d+)(\.\d+)?[sup]*)|(\.\d+[sup]*)|([A-Za-z][sup]*))
bool match_asmd_operand(const U32& text, std::size_t pos, std::size_t* end) {
    // 备选 A：(-?)((\d+)(\.\d+)?[sup]*)
    {
        std::size_t q = pos;
        if (q < text.size() && text[q] == U'-') {
            ++q;
        }
        if (q < text.size() && is_digit(text[q])) {
            ++q;
            while (q < text.size() && is_digit(text[q])) {
                ++q;
            }
            if (q + 1 < text.size() && text[q] == U'.' && is_digit(text[q + 1])) {
                ++q;
                while (q < text.size() && is_digit(text[q])) {
                    ++q;
                }
            }
            while (q < text.size() && is_superscript(text[q])) {
                ++q;
            }
            *end = q;
            return true;
        }
    }
    // 备选 B：(\.\d+[sup]*)
    if (pos + 1 < text.size() && text[pos] == U'.' && is_digit(text[pos + 1])) {
        std::size_t q = pos + 1;
        while (q < text.size() && is_digit(text[q])) {
            ++q;
        }
        while (q < text.size() && is_superscript(text[q])) {
            ++q;
        }
        *end = q;
        return true;
    }
    // 备选 C：([A-Za-z][sup]*)
    if (pos < text.size() && is_alpha(text[pos])) {
        std::size_t q = pos + 1;
        while (q < text.size() && is_superscript(text[q])) {
            ++q;
        }
        *end = q;
        return true;
    }
    return false;
}

// num.py RE_ASMD / replace_asmd：group(1) + asmd_map[group(8)] + group(9)
U32 Normalizer::sub_asmd(const U32& text) const {
    return re_sub(text, [](const U32& t, std::size_t pos, std::size_t* end, U32* repl) {
        std::size_t first_end = 0;
        if (!match_asmd_operand(t, pos, &first_end)) {
            return false;
        }
        if (first_end >= t.size()) {
            return false;
        }
        U32View op_name;
        switch (t[first_end]) {
            case U'+':
                op_name = U"加";
                break;
            case U'-':
                op_name = U"减";
                break;
            case U'×':
                op_name = U"乘";
                break;
            case U'÷':
                op_name = U"除";
                break;
            case U'=':
                op_name = U"等于";
                break;
            default:
                return false;
        }
        std::size_t second_end = 0;
        if (!match_asmd_operand(t, first_end + 1, &second_end)) {
            return false;
        }
        U32 out = t.substr(pos, first_end - pos);
        out += op_name;
        out += t.substr(first_end + 1, second_end - first_end - 1);
        *end = second_end;
        *repl = std::move(out);
        return true;
    });
}

// num.py RE_POWER / replace_power：上标串 -> "的" + 数字字母 + "次方"
U32 Normalizer::sub_power(const U32& text) const {
    return re_sub(text, [](const U32& t, std::size_t pos, std::size_t* end, U32* repl) {
        std::size_t p = pos;
        U32 mapped;
        while (p < t.size() && is_superscript(t[p])) {
            switch (t[p]) {
                case U'\u2070':
                    mapped += U'0';
                    break;
                case U'\u00B9':
                    mapped += U'1';
                    break;
                case U'\u00B2':
                    mapped += U'2';
                    break;
                case U'\u00B3':
                    mapped += U'3';
                    break;
                case U'\u2074':
                    mapped += U'4';
                    break;
                case U'\u2075':
                    mapped += U'5';
                    break;
                case U'\u2076':
                    mapped += U'6';
                    break;
                case U'\u2077':
                    mapped += U'7';
                    break;
                case U'\u2078':
                    mapped += U'8';
                    break;
                case U'\u2079':
                    mapped += U'9';
                    break;
                case U'\u02E3':
                    mapped += U'x';
                    break;
                case U'\u02B8':
                    mapped += U'y';
                    break;
                case U'\u207F':
                    mapped += U'n';
                    break;
                default:
                    break;
            }
            ++p;
        }
        U32 out = U"的";
        out += mapped;
        out += U"次方";
        *end = p;
        *repl = std::move(out);
        return true;
    });
}

// num.py RE_FRAC / replace_frac：(-?)(\d+)/(\d+) -> [负]分母分之分子
U32 Normalizer::sub_frac(const U32& text) const {
    return re_sub(text, [this](const U32& t, std::size_t pos, std::size_t* end, U32* repl) {
        std::size_t p = pos;
        bool has_sign = false;
        if (p < t.size() && t[p] == U'-') {
            has_sign = true;
            ++p;
        }
        if (p >= t.size() || !is_digit(t[p])) {
            return false;
        }
        const std::size_t nominator_begin = p;
        while (p < t.size() && is_digit(t[p])) {
            ++p;
        }
        const std::size_t nominator_end = p;
        if (p >= t.size() || t[p] != U'/') {
            return false;
        }
        ++p;
        if (p >= t.size() || !is_digit(t[p])) {
            return false;
        }
        const std::size_t denominator_begin = p;
        while (p < t.size() && is_digit(t[p])) {
            ++p;
        }
        const std::size_t denominator_end = p;
        U32 out;
        if (has_sign) {
            out += U"负";
        }
        out += num2str(t.substr(denominator_begin, denominator_end - denominator_begin));
        out += U"分之";
        out += num2str(t.substr(nominator_begin, nominator_end - nominator_begin));
        *end = p;
        *repl = std::move(out);
        return true;
    });
}

// num.py RE_PERCENTAGE / replace_percentage：(-?)(\d+(\.\d+)?)% -> [负]百分之X
U32 Normalizer::sub_percentage(const U32& text) const {
    return re_sub(text, [this](const U32& t, std::size_t pos, std::size_t* end, U32* repl) {
        std::size_t p = pos;
        bool has_sign = false;
        if (p < t.size() && t[p] == U'-') {
            has_sign = true;
            ++p;
        }
        if (p >= t.size() || !is_digit(t[p])) {
            return false;
        }
        const std::size_t number_begin = p;
        while (p < t.size() && is_digit(t[p])) {
            ++p;
        }
        if (p + 1 < t.size() && t[p] == U'.' && is_digit(t[p + 1])) {
            ++p;
            while (p < t.size() && is_digit(t[p])) {
                ++p;
            }
        }
        const std::size_t number_end = p;
        if (p >= t.size() || t[p] != U'%') {
            return false;
        }
        ++p;
        U32 out;
        if (has_sign) {
            out += U"负";
        }
        out += U"百分之";
        out += num2str(t.substr(number_begin, number_end - number_begin));
        *end = p;
        *repl = std::move(out);
        return true;
    });
}

// phonecode.phone2str（mobile=True）：strip('+') -> split() -> verbalize_digit(alt_one) '，' join
// 否则（固话/400）：split('-') -> 同样逐段读数字
U32 Normalizer::phone2str(const U32& phone, bool mobile) const {
    U32 out;
    if (mobile) {
        std::size_t begin = 0;
        std::size_t end = phone.size();
        while (begin < end && phone[begin] == U'+') {
            ++begin;
        }
        while (end > begin && phone[end - 1] == U'+') {
            --end;
        }
        const U32 stripped = phone.substr(begin, end - begin);
        std::vector<U32> parts;
        std::size_t i = 0;
        while (i < stripped.size()) {
            while (i < stripped.size() && is_py_space(stripped[i])) {
                ++i;
            }
            if (i >= stripped.size()) {
                break;
            }
            const std::size_t part_begin = i;
            while (i < stripped.size() && !is_py_space(stripped[i])) {
                ++i;
            }
            parts.push_back(stripped.substr(part_begin, i - part_begin));
        }
        for (std::size_t part = 0; part < parts.size(); ++part) {
            if (part != 0) {
                out += U"，";
            }
            out += verbalize_digit(parts[part], true);
        }
        return out;
    }
    std::size_t part_begin = 0;
    bool first = true;
    for (std::size_t i = 0; i <= phone.size(); ++i) {
        if (i == phone.size() || phone[i] == U'-') {
            if (!first) {
                out += U"，";
            }
            out += verbalize_digit(phone.substr(part_begin, i - part_begin), true);
            first = false;
            part_begin = i + 1;
        }
    }
    return out;
}

// phonecode.RE_MOBILE_PHONE / replace_mobile：
// (?<!\d)((\+?86 ?)?1([38]\d|5[0-35-9]|7[678]|9[89])\d{8})(?!\d)
U32 Normalizer::sub_mobile(const U32& text) const {
    return re_sub(text, [this](const U32& t, std::size_t pos, std::size_t* end, U32* repl) {
        if (pos > 0 && is_digit(t[pos - 1])) {
            return false;
        }
        const auto main_ok = [&t](std::size_t start, std::size_t* out_end) -> bool {
            std::size_t r = start;
            if (r >= t.size() || t[r] != U'1') {
                return false;
            }
            ++r;
            if (r + 1 >= t.size()) {
                return false;
            }
            const char32_t a = t[r];
            const char32_t b = t[r + 1];
            bool ok = false;
            if (a == U'3' || a == U'8') {
                ok = is_digit(b);
            } else if (a == U'5') {
                ok = (b >= U'0' && b <= U'3') || (b >= U'5' && b <= U'9');
            } else if (a == U'7') {
                ok = b >= U'6' && b <= U'8';
            } else if (a == U'9') {
                ok = b == U'8' || b == U'9';
            }
            if (!ok) {
                return false;
            }
            r += 2;
            for (int i = 0; i < 8; ++i) {
                if (r >= t.size() || !is_digit(t[r])) {
                    return false;
                }
                ++r;
            }
            if (r < t.size() && is_digit(t[r])) {
                return false;
            }
            *out_end = r;
            return true;
        };
        // (\+?86 ?)? 前缀（可回溯为“无前缀”）
        std::size_t prefix_end = pos;
        bool has_prefix = false;
        {
            std::size_t q = pos;
            if (q < t.size() && t[q] == U'+') {
                ++q;
            }
            if (q + 1 < t.size() && t[q] == U'8' && t[q + 1] == U'6') {
                q += 2;
                if (q < t.size() && t[q] == U' ') {
                    ++q;
                }
                prefix_end = q;
                has_prefix = true;
            }
        }
        std::size_t match_end = 0;
        if (has_prefix && main_ok(prefix_end, &match_end)) {
            *end = match_end;
            *repl = phone2str(t.substr(pos, match_end - pos), true);
            return true;
        }
        if (main_ok(pos, &match_end)) {
            *end = match_end;
            *repl = phone2str(t.substr(pos, match_end - pos), true);
            return true;
        }
        return false;
    });
}

// phonecode.RE_TELEPHONE：((0(10|2[1-3]|[3-9]\d{2})-?)?[1-9]\d{6,7})
U32 Normalizer::sub_telephone(const U32& text) const {
    return re_sub(text, [this](const U32& t, std::size_t pos, std::size_t* end, U32* repl) {
        if (pos > 0 && is_digit(t[pos - 1])) {
            return false;
        }
        const auto main_ok = [&t](std::size_t start, std::size_t* out_end) -> bool {
            std::size_t r = start;
            if (r >= t.size() || t[r] < U'1' || t[r] > U'9') {
                return false;
            }
            ++r;
            std::size_t available = 0;
            std::size_t scan = r;
            while (available < 7 && scan < t.size() && is_digit(t[scan])) {
                ++scan;
                ++available;
            }
            if (available < 6) {
                return false;
            }
            if (available == 7 && (scan >= t.size() || !is_digit(t[scan]))) {
                *out_end = scan;
                return true;
            }
            const std::size_t six_end = r + 6;
            if (six_end >= t.size() || !is_digit(t[six_end])) {
                *out_end = six_end;
                return true;
            }
            return false;
        };
        // (0(10|2[1-3]|[3-9]\d{2})-?)? 区号（可回溯为“无区号”）
        std::size_t area_end = pos;
        bool has_area = false;
        if (pos + 2 < t.size() && t[pos] == U'0') {
            if (t[pos + 1] == U'1' && t[pos + 2] == U'0') {
                area_end = pos + 3;  // "0" + "10"
                has_area = true;
            } else if (t[pos + 1] == U'2' && t[pos + 2] >= U'1' && t[pos + 2] <= U'3') {
                area_end = pos + 3;  // "0" + "2[1-3]"
                has_area = true;
            } else if (t[pos + 1] >= U'3' && t[pos + 1] <= U'9' && pos + 3 < t.size() &&
                       is_digit(t[pos + 2]) && is_digit(t[pos + 3])) {
                area_end = pos + 4;  // "0" + "[3-9]\d{2}"
                has_area = true;
            }
            if (has_area && area_end < t.size() && t[area_end] == U'-') {
                ++area_end;
            }
        }
        std::size_t match_end = 0;
        if (has_area && main_ok(area_end, &match_end)) {
            *end = match_end;
            *repl = phone2str(t.substr(pos, match_end - pos), false);
            return true;
        }
        if (main_ok(pos, &match_end)) {
            *end = match_end;
            *repl = phone2str(t.substr(pos, match_end - pos), false);
            return true;
        }
        return false;
    });
}

// phonecode.RE_NATIONAL_UNIFORM_NUMBER：(400)(-)?\d{3}(-)?\d{4}
U32 Normalizer::sub_national_uniform(const U32& text) const {
    return re_sub(text, [this](const U32& t, std::size_t pos, std::size_t* end, U32* repl) {
        if (pos + 2 >= t.size() || t[pos] != U'4' || t[pos + 1] != U'0' || t[pos + 2] != U'0') {
            return false;
        }
        std::size_t p = pos + 3;
        if (p < t.size() && t[p] == U'-') {
            ++p;
        }
        for (int i = 0; i < 3; ++i) {
            if (p >= t.size() || !is_digit(t[p])) {
                return false;
            }
            ++p;
        }
        if (p < t.size() && t[p] == U'-') {
            ++p;
        }
        for (int i = 0; i < 4; ++i) {
            if (p >= t.size() || !is_digit(t[p])) {
                return false;
            }
            ++p;
        }
        *end = p;
        *repl = phone2str(t.substr(pos, p - pos), false);
        return true;
    });
}

// num.py RE_RANGE（含 (?<!..) / (?!..) 前后瞻）：
// ((-?)((\d+)(\.\d+)?))[-~]((-?)((\d+)(\.\d+)?)) -> first 到 second（各自再过 RE_NUMBER）
U32 Normalizer::sub_range(const U32& text) const {
    return re_sub(text, [this](const U32& t, std::size_t pos, std::size_t* end, U32* repl) {
        if (pos > 0 && is_range_boundary(t[pos - 1])) {
            return false;
        }
        // 第一段 (-?)((\d+)(\.\d+)?)
        std::size_t first_end = 0;
        {
            std::size_t q = pos;
            if (q < t.size() && t[q] == U'-') {
                ++q;
            }
            if (q >= t.size() || !is_digit(t[q])) {
                return false;
            }
            ++q;
            while (q < t.size() && is_digit(t[q])) {
                ++q;
            }
            if (q + 1 < t.size() && t[q] == U'.' && is_digit(t[q + 1])) {
                ++q;
                while (q < t.size() && is_digit(t[q])) {
                    ++q;
                }
            }
            first_end = q;
        }
        if (first_end >= t.size() || (t[first_end] != U'-' && t[first_end] != U'~')) {
            return false;
        }
        const std::size_t separator = first_end;
        // 第二段候选：贪婪（含小数）优先，必要时回溯去掉小数（Python 正则回溯语义）
        std::size_t candidates[2] = {0, 0};
        std::size_t candidate_count = 0;
        {
            std::size_t q = separator + 1;
            if (q < t.size() && t[q] == U'-') {
                ++q;
            }
            if (q >= t.size() || !is_digit(t[q])) {
                return false;
            }
            ++q;
            while (q < t.size() && is_digit(t[q])) {
                ++q;
            }
            const std::size_t integer_end = q;
            if (q + 1 < t.size() && t[q] == U'.' && is_digit(t[q + 1])) {
                ++q;
                while (q < t.size() && is_digit(t[q])) {
                    ++q;
                }
                candidates[candidate_count++] = q;
                candidates[candidate_count++] = integer_end;
            } else {
                candidates[candidate_count++] = q;
            }
        }
        for (std::size_t i = 0; i < candidate_count; ++i) {
            const std::size_t second_end = candidates[i];
            if (second_end < t.size() && is_range_boundary(t[second_end])) {
                continue;
            }
            U32 out = number_sub(t.substr(pos, separator - pos));
            out += U"到";
            out += number_sub(t.substr(separator + 1, second_end - separator - 1));
            *end = second_end;
            *repl = std::move(out);
            return true;
        }
        return false;
    });
}

// num.py RE_INTEGER / replace_negative_num：(-)(\d+) -> 负X
U32 Normalizer::sub_integer(const U32& text) const {
    return re_sub(text, [this](const U32& t, std::size_t pos, std::size_t* end, U32* repl) {
        if (t[pos] != U'-' || pos + 1 >= t.size() || !is_digit(t[pos + 1])) {
            return false;
        }
        std::size_t p = pos + 1;
        while (p < t.size() && is_digit(t[p])) {
            ++p;
        }
        U32 out = U"负";
        out += num2str(t.substr(pos + 1, p - pos - 1));
        *end = p;
        *repl = std::move(out);
        return true;
    });
}

// num.py RE_VERSION_NUM / replace_vrsion_num：((\d+)(\.\d+)(\.\d+)?(\.\d+)+)
// 至少两个点段；逐字符读（'.' -> 点，数字 -> num2str，不聚合）
U32 Normalizer::sub_version(const U32& text) const {
    return re_sub(text, [this](const U32& t, std::size_t pos, std::size_t* end, U32* repl) {
        std::size_t p = pos;
        if (p >= t.size() || !is_digit(t[p])) {
            return false;
        }
        while (p < t.size() && is_digit(t[p])) {
            ++p;
        }
        std::size_t groups = 0;
        for (;;) {
            if (p + 1 < t.size() && t[p] == U'.' && is_digit(t[p + 1])) {
                ++p;
                while (p < t.size() && is_digit(t[p])) {
                    ++p;
                }
                ++groups;
            } else {
                break;
            }
        }
        if (groups < 2) {
            return false;
        }
        U32 out;
        out.reserve(p - pos);
        for (std::size_t i = pos; i < p; ++i) {
            if (t[i] == U'.') {
                out += U"点";
            } else {
                const std::size_t index = static_cast<std::size_t>(t[i] - U'0');
                out += tables_.digits[index < 10 ? index : 0];
            }
        }
        *end = p;
        *repl = std::move(out);
        return true;
    });
}

// num.py RE_DECIMAL_NUM / replace_number：(-?)((\d+)(\.\d+))|(\.(\d+))
U32 Normalizer::sub_decimal(const U32& text) const {
    return re_sub(text, [this](const U32& t, std::size_t pos, std::size_t* end, U32* repl) {
        // 第一备选：(-?)((\d+)(\.\d+))
        {
            std::size_t p = pos;
            bool has_sign = false;
            if (p < t.size() && t[p] == U'-') {
                has_sign = true;
                ++p;
            }
            if (p < t.size() && is_digit(t[p])) {
                const std::size_t number_begin = p;
                ++p;
                while (p < t.size() && is_digit(t[p])) {
                    ++p;
                }
                if (p + 1 < t.size() && t[p] == U'.' && is_digit(t[p + 1])) {
                    ++p;
                    while (p < t.size() && is_digit(t[p])) {
                        ++p;
                    }
                    U32 out;
                    if (has_sign) {
                        out += U"负";
                    }
                    out += num2str(t.substr(number_begin, p - number_begin));
                    *end = p;
                    *repl = std::move(out);
                    return true;
                }
            }
        }
        // 第二备选：(\.(\d+))
        if (pos + 1 < t.size() && t[pos] == U'.' && is_digit(t[pos + 1])) {
            std::size_t p = pos + 1;
            while (p < t.size() && is_digit(t[p])) {
                ++p;
            }
            *end = p;
            *repl = num2str(t.substr(pos, p - pos));
            return true;
        }
        return false;
    });
}

// num.py RE_POSITIVE_QUANTIFIERS / replace_positive_quantifier：
// (\d+)([多余几\+])? + COM_QUANTIFIERS -> num2str(数字)（二->两）+ 可选字（+->多）+ 量词
U32 Normalizer::sub_positive_quantifier(const U32& text) const {
    return re_sub(text, [this](const U32& t, std::size_t pos, std::size_t* end, U32* repl) {
        const std::size_t digits = digit_run(t, pos);
        if (digits == 0) {
            return false;
        }
        std::size_t p = pos + digits;
        char32_t optional_char = 0;
        bool has_optional = false;
        if (p < t.size() && (t[p] == U'多' || t[p] == U'余' || t[p] == U'几' || t[p] == U'+')) {
            optional_char = t[p];
            has_optional = true;
            ++p;
        }
        if (p >= t.size()) {
            return false;
        }
        std::size_t quantifier_end = 0;
        bool quantifier_ok = false;
        if (tables_.quant_dispatch.usable) {
            const auto bucket = tables_.quant_dispatch.by_first.find(t[p]);
            if (bucket != tables_.quant_dispatch.by_first.end()) {
                for (const QuantTerm* term : bucket->second) {
                    if (match_quant_terms(*term, 0, t, p, &quantifier_end)) {
                        quantifier_ok = true;
                        break;
                    }
                }
            }
        } else {
            quantifier_ok = match_quantifier(tables_.quantifier, t, p, &quantifier_end);
        }
        if (!quantifier_ok) {
            return false;
        }
        U32 out = num2str(t.substr(pos, digits));
        if (out == U"二") {
            out = U"两";
        }
        if (has_optional) {
            out += (optional_char == U'+') ? U32(U"多") : U32(1, optional_char);
        }
        out += t.substr(p, quantifier_end - p);
        *end = quantifier_end;
        *repl = std::move(out);
        return true;
    });
}

// num.py RE_DEFAULT_NUM / replace_default_num：\d{3}\d* -> 逐位读（alt_one）
U32 Normalizer::sub_default_num(const U32& text) const {
    return re_sub(text, [this](const U32& t, std::size_t pos, std::size_t* end, U32* repl) {
        const std::size_t digits = digit_run(t, pos);
        if (digits < 3) {
            return false;
        }
        *end = pos + digits;
        *repl = verbalize_digit(t.substr(pos, digits), true);
        return true;
    });
}

// num.py RE_NUMBER（与 RE_RANGE 内层共用）
U32 Normalizer::number_sub(const U32& text) const {
    return re_sub(text, [this](const U32& t, std::size_t pos, std::size_t* end, U32* repl) {
        // 第一备选：(-?)((\d+)(\.\d+)?)
        {
            std::size_t p = pos;
            bool has_sign = false;
            if (p < t.size() && t[p] == U'-') {
                has_sign = true;
                ++p;
            }
            if (p < t.size() && is_digit(t[p])) {
                const std::size_t number_begin = p;
                ++p;
                while (p < t.size() && is_digit(t[p])) {
                    ++p;
                }
                if (p + 1 < t.size() && t[p] == U'.' && is_digit(t[p + 1])) {
                    ++p;
                    while (p < t.size() && is_digit(t[p])) {
                        ++p;
                    }
                }
                U32 out;
                if (has_sign) {
                    out += U"负";
                }
                out += num2str(t.substr(number_begin, p - number_begin));
                *end = p;
                *repl = std::move(out);
                return true;
            }
        }
        // 第二备选：(\.(\d+))
        if (pos + 1 < t.size() && t[pos] == U'.' && is_digit(t[pos + 1])) {
            std::size_t p = pos + 1;
            while (p < t.size() && is_digit(t[p])) {
                ++p;
            }
            *end = p;
            *repl = num2str(t.substr(pos, p - pos));
            return true;
        }
        return false;
    });
}

// num.py RE_NUMBER（普通数字，替换顺序最后）
U32 Normalizer::sub_number(const U32& text) const { return number_sub(text); }

// tranditional_to_simplified 之后已经处理完；_post_replace 末尾的过滤
U32 Normalizer::post_replace(const U32& sentence) const {
    U32 current;
    if (tables_.post_simple) {
        // 单趟映射（与“按序 51 次 replace_all”等价：key 均为单字符且 value 不含 key 字符）
        current.reserve(sentence.size());
        for (const char32_t c : sentence) {
            const auto it = tables_.post_map.find(c);
            if (it != tables_.post_map.end()) {
                current += it->second;
            } else {
                current.push_back(c);
            }
        }
    } else {
        current = sentence;
        for (const ZhNormTables::Pair& item : tables_.post) {
            if (contains_sub(current, item.from)) {
                current = replace_all(current, item.from, item.to);
            }
        }
    }
    U32 out;
    out.reserve(current.size());
    for (const char32_t c : current) {
        if (kPostRemoveChars.find(c) == U32View::npos) {
            out.push_back(c);
        }
    }
    return out;
}

// chinese2.replace_punctuation：嗯->恩、呣->母、rep_map（有序可选分支正则）、字符过滤
U32 Normalizer::replace_punctuation(const U32& sentence) const {
    U32 text = replace_all(sentence, U"嗯", U"恩");
    text = replace_all(text, U"呣", U"母");

    U32 replaced;
    replaced.reserve(text.size());
    std::size_t pos = 0;
    const ZhNormTables::RepFast& fast = tables_.rep_fast;
    while (pos < text.size()) {
        bool matched = false;
        if (!fast.simple) {
            // 通用路径：按 rep_map 插入序做 alternation 匹配（= Python "|".join 语义）
            for (const ZhNormTables::Pair& item : tables_.rep) {
                if (prefix_of(text, pos, item.from)) {
                    replaced += item.to;
                    pos += item.from.size();
                    matched = true;
                    break;
                }
            }
        } else {
            // 快速路径：多字符 key（"..."）先试，再 O(1) 查单字符表
            for (const ZhNormTables::Pair& item : fast.multis) {
                if (prefix_of(text, pos, item.from)) {
                    replaced += item.to;
                    pos += item.from.size();
                    matched = true;
                    break;
                }
            }
            if (!matched) {
                const auto single = fast.singles.find(text[pos]);
                if (single != fast.singles.end()) {
                    replaced += single->second;
                    ++pos;
                    matched = true;
                }
            }
        }
        if (!matched) {
            replaced.push_back(text[pos]);
            ++pos;
        }
    }

    U32 out;
    out.reserve(replaced.size());
    for (const char32_t c : replaced) {
        if (is_cjk_basic(c) || kPunctuationChars.find(c) != U32View::npos) {
            out.push_back(c);
        }
    }
    return out;
}

// chinese2.replace_consecutive_punctuation：连续标点只保留第一个
U32 Normalizer::replace_consecutive_punctuation(const U32& text) const {
    U32 out;
    out.reserve(text.size());
    for (const char32_t c : text) {
        if (kPunctuationChars.find(c) != U32View::npos && !out.empty() &&
            kPunctuationChars.find(out.back()) != U32View::npos) {
            continue;
        }
        out.push_back(c);
    }
    return out;
}

// ===========================================================================
// 11. 单句规范化（替换顺序与 text_normlization.normalize_sentence 完全一致）
// ===========================================================================

U32 Normalizer::normalize_sentence(const U32& sentence) const {
    // 基础字符转换：繁->简 + 全角字母/数字/空格转半角
    U32 s = apply_char_convert(sentence);

    // 数字相关 NSW verbalization
    s = sub_date(s);
    s = sub_date2(s);

    // range first
    s = sub_time_range(s);
    s = sub_time(s);

    // ~ -> 至；温度；单位（无边界子串替换）
    s = sub_to_range(s);
    s = sub_temperature(s);
    s = replace_measure(s);

    // 四则运算：while RE_ASMD.search(sentence): sentence = RE_ASMD.sub(...)
    // 没有任何运算符时 RE_ASMD 不可能命中，直接跳过整个循环。
    bool has_operator = false;
    for (const char32_t c : s) {
        if (c == U'+' || c == U'-' || c == U'×' || c == U'÷' || c == U'=') {
            has_operator = true;
            break;
        }
    }
    if (has_operator) {
        while (true) {
            U32 next = sub_asmd(s);
            if (next == s) {
                break;
            }
            s = std::move(next);
        }
    }
    s = sub_power(s);

    s = sub_frac(s);
    s = sub_percentage(s);
    s = sub_mobile(s);

    s = sub_telephone(s);
    s = sub_national_uniform(s);

    s = sub_range(s);

    s = sub_integer(s);
    s = sub_version(s);
    s = sub_decimal(s);
    s = sub_positive_quantifier(s);
    s = sub_default_num(s);
    s = sub_number(s);
    s = post_replace(s);
    return s;
}

// ===========================================================================
// 12. chinese2.text_normalize：分句 -> 逐句 normalize_sentence + replace_punctuation
//     -> 拼接 -> replace_consecutive_punctuation
// ===========================================================================

U32 Normalizer::text_normalize(const U32& text) const {
    const std::vector<U32> sentences = split_sentences(text);
    U32 dest;
    for (const U32& sentence : sentences) {
        dest += replace_punctuation(normalize_sentence(sentence));
    }
    return replace_consecutive_punctuation(dest);
}

U32 Normalizer::cantonese_text_normalize(const U32& text) const {
    constexpr U32View from = U"：；，。！？\n·、$“”\"‘’（）()《》【】[]—～~「」";
    constexpr U32View to = U",,,.!?.,,.'''''''''''''''---''";
    static_assert(from.size() == to.size());
    U32 normalized;
    for (const U32& sentence : split_sentences(text)) {
        const U32 clean = normalize_sentence(sentence);
        for (std::size_t i = 0; i < clean.size(); ++i) {
            if (U32View(clean).substr(i).starts_with(U"...")) {
                normalized.push_back(U'…');
                i += 2;
                continue;
            }
            auto character = clean[i];
            if (const auto mapped = from.find(character); mapped != U32View::npos) character = to[mapped];
            if ((character >= 0x4e00 && character <= 0x9fa5) || U32View(U"!?…,.-").find(character) != U32View::npos) {
                normalized.push_back(character);
            }
        }
    }
    return normalized;
}

}  // namespace

// ===========================================================================
// 13. 公共入口
// ===========================================================================

std::optional<Error> zh_text_normalize(std::string_view text, const data::FrontendData& data,
                                       std::string* norm_out) {
    if (norm_out == nullptr) {
        return Error{"zh_norm_data", "norm_out is null", {}};
    }
    std::shared_ptr<const ZhNormTables> tables;
    if (auto err = get_tables(data, &tables)) {
        return err;
    }

    const U32 input = to_u32(text);

    // cleaner.clean_text 的 special 预处理（only zh）：
    //   for special_s, special_l, target_symbol in special:
    //       if special_s in text and language == special_l: return clean_special(...)
    // 即按表顺序命中第一个符号，replace(符号, ",") 后直接 text_normalize（不再检查后面的符号）。
    U32 preprocessed = input;
    for (const U32& symbol : tables->special) {
        if (contains_sub(input, symbol)) {
            preprocessed = replace_all(input, symbol, U",");
            break;
        }
    }

    const Normalizer normalizer(*tables);
    *norm_out = to_utf8(normalizer.text_normalize(preprocessed));
    return std::nullopt;
}

std::optional<Error> yue_text_normalize(std::string_view text, const data::FrontendData& data,
                                       std::string* norm_out) {
    std::shared_ptr<const ZhNormTables> tables;
    if (auto err = get_tables(data, &tables)) return err;
    *norm_out = to_utf8(Normalizer(*tables).cantonese_text_normalize(to_u32(text)));
    return std::nullopt;
}

}  // namespace gsv::frontend
