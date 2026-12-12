export module gsv.frontend.en;
import std;
export import voc.models.neural_g2p.english;
export import gsv.frontend.data;
export import gsv.frontend.frontend_types;
export import gsv.frontend.utf8;

export extern "C++" {

// ============================================================================
// src/frontend/en/en_clean_text.hpp —— 英文段 clean_text（对外公共头）
//
// 对应 GPT_SoVITS/text/cleaner.py:46-50 的 en 分支：
//   norm_text = english.text_normalize(text)
//   phones = english.g2p(norm_text)          # symbols2 符号字符串
//   if len(phones) < 4: phones = [","] + phones
//   phones = ["UNK" if ph not in symbols2 else ph for ph in phones]  # -> symbols2 id
//
// 注意：get_phones_and_bert 层 "len(phones) < 6 时用 '.'+text 递归" 的补点逻辑
//       属于上层的 process()，不在本模块（本模块输入是"一个 LangSegmenter en 段的文本"）。
//
// 数据依赖：out/models/frontend/en/{cmudict,namedict,homographs,pos_tagger,wordsegment,neural_g2p}.bin
// 生命周期：data 必须比本模块的缓存模型活得久（string_view 指向 data 的内存）。
// ============================================================================

namespace gsv::frontend::data {
class FrontendData;
}  // namespace gsv::frontend::data

namespace gsv::frontend::en {

// en 段 clean_text：返回 norm_text 与 symbols2 id 序列。
std::optional<Error> en_clean_text(std::string_view text, const data::FrontendData& data, EnCleanResult* out);

}  // namespace gsv::frontend::en

// ============================================================================
// src/frontend/en/en_common.hpp —— 英文前端的公共小工具（内部头，不对外暴露）
//
// 语义约定：尽量逐条复刻 Python 侧对象的行为：
//   - 文本按码点处理（Python str 也是码点），UTF-8 只是存储形式
//   - py_is_space  == Python re 的 \s（Unicode 空白）
//   - py_is_word   == Python re 的 \w（近似；本模块可达域为 ASCII，见各模块说明）
// ============================================================================

namespace gsv::frontend::en {

using Cps = std::vector<char32_t>;

inline Error make_error(std::string code, std::string message, std::string repro = {}) {
    return Error{std::move(code), std::move(message), std::move(repro)};
}

// Python re 的 \s（Unicode 空白）；见 CPython sre 的 WHITESPACE 定义。
bool py_is_space(char32_t cp) noexcept;

// Python re 的 \w 近似（含下划线；ASCII 精确，非 ASCII 走 utf8::is_word_codepoint）。
bool py_is_word(char32_t cp) noexcept;

inline bool is_ascii_digit(char32_t cp) noexcept { return cp >= U'0' && cp <= U'9'; }
inline bool is_ascii_upper(char32_t cp) noexcept { return cp >= U'A' && cp <= U'Z'; }
inline bool is_ascii_lower(char32_t cp) noexcept { return cp >= U'a' && cp <= U'z'; }
inline bool is_ascii_alpha(char32_t cp) noexcept { return is_ascii_upper(cp) || is_ascii_lower(cp); }
inline bool is_ascii_alnum(char32_t cp) noexcept { return is_ascii_alpha(cp) || is_ascii_digit(cp); }
inline char32_t ascii_lower(char32_t cp) noexcept { return is_ascii_upper(cp) ? cp - U'A' + U'a' : cp; }
inline char32_t ascii_upper(char32_t cp) noexcept { return is_ascii_lower(cp) ? cp - U'a' + U'A' : cp; }

// Python str.lower() 的 ASCII 子集（非 ASCII 原样返回）。
std::string lower_ascii(std::string_view s);

// Python str.istitle() 的 ASCII 语义（非 ASCII 视为 uncased；en norm_text 域为 ASCII）。
bool istitle_ascii(std::string_view s);

bool starts_with(std::string_view s, std::string_view prefix) noexcept;
bool ends_with(std::string_view s, std::string_view suffix) noexcept;

// Cps <-> std::string
inline Cps to_cps(std::string_view s) { return gsv::utf8::to_codepoints(s); }
inline std::string from_cps(const Cps& cps) { return gsv::utf8::from_codepoints(cps); }
std::string cps_slice(const Cps& cps, std::size_t begin, std::size_t end);
void append_cps(Cps* out, const Cps& extra);
void append_ascii(Cps* out, std::string_view ascii);

// Python str.strip()（去两端 Unicode 空白）
std::string py_strip(std::string_view s);

// Python str.split(sep) / split(sep, maxsplit)（sep 为非空字面量）
std::vector<std::string> py_split(std::string_view s, std::string_view sep, int maxsplit = -1);

// Python str.splitext? 不需要；保留 join。
std::string py_join(const std::vector<std::string>& parts, std::string_view sep);

// Python re.sub(r"\s+", " ", s)（Unicode 空白折叠）
std::string collapse_whitespace(std::string_view s);

// 把 UTF-8 字符串按码点倒序？不需要。
}  // namespace gsv::frontend::en

// ============================================================================
// src/frontend/en/en_g2p.hpp —— GPT-SoVITS english.g2p（en_G2p 覆盖版）
//
// 严格复刻 GPT_SoVITS/text/english.py:248-368（en_G2p.__call__/qryword、g2p 过滤与
// replace_phs）以及 g2p_en 2.1.0 的 5 级回退：
//   cmudict -> namedict(仅 istitle) -> 长度<=3 逐字母 -> 's 所有格 -> wordsegment ->
//   neural predict
// 输出仍是"symbols2 里的符号字符串"，由 cleaner 的规则映射成 id。
// ============================================================================

namespace gsv::frontend::en {

class EnModels;

class EnglishG2p {
public:
    std::optional<Error> load(const EnModels& models);

    // english.g2p(norm_text) -> symbols2 符号列表（已完成 <unk>->UNK 与 replace_phs 过滤）
    std::optional<Error> g2p(std::string_view norm_text, std::vector<std::string>* symbols) const;

    // 供单测：en_G2p.qryword
    std::optional<Error> qryword(std::string_view o_word, std::vector<std::string>* phones) const;

private:
    const EnModels* models_ = nullptr;
};

}  // namespace gsv::frontend::en

// ============================================================================
// src/frontend/en/en_pos.hpp —— nltk PerceptronTagger(averaged_perceptron_tagger_eng) 推理
//
// 严格复刻 nltk 3.10.4：
//   nltk/tag/perceptron.py  PerceptronTagger.normalize / _get_features / tag
//   AveragedPerceptron.predict：scores=defaultdict(float)；按 features 插入顺序累加
//   value*weight；best=max(classes, key=lambda label:(scores[label], label))
// 权重/特征/标签直接来自 out/models/frontend/en/pos_tagger.bin（feat 已按字符串排序，
// 每个 feat 的 (tag,weight) 按 class_id 排序；对同一 label 的累加只与 feature 顺序有关，
// 因此与 Python 的浮点累加顺序逐位一致）。
// ============================================================================

namespace gsv::frontend::en {

class PosTagger {
public:
    std::optional<Error> load(const data::GsvfFile& file);

    // nltk.tag.pos_tag(tokens): 返回与 tokens 等长的 tag 字符串
    std::optional<Error> tag(const std::vector<std::string>& tokens, std::vector<std::string>* tags) const;

    std::size_t class_count() const noexcept { return classes_.size(); }

private:
    std::string normalize(std::string_view word) const;
    std::string predict(const std::vector<std::string>& features) const;

    std::vector<std::string_view> classes_;
    std::unordered_map<std::string_view, std::pair<std::uint32_t, std::uint32_t>> feat_index_;
    std::span<const std::uint32_t> feat_off_;
    std::span<const std::uint8_t> feat_tag_;
    std::span<const std::uint8_t> feat_w_;
    std::unordered_map<std::string_view, std::uint8_t> tagdict_;
};

}  // namespace gsv::frontend::en

// ============================================================================
// src/frontend/en/en_wordsegment.hpp —— wordsegment 1.3.1 的等价移植
//
// 严格复刻 wordsegment/__init__.py：
//   score(word, previous=None)：unigram 概率 / stupid backoff bigram / OOV 长度惩罚
//   isegment(text)：clean -> 按 250 字符分块递归 search（prefix 保留最后 5 词）
//   divide(limit=24)、search 的 max((prefix_score+suffix_score, [prefix]+words)) 元组比较
//   全部用 double（Python float 是 f64），log10 走 C 运行库（与 CPython 同）。
// ============================================================================

namespace gsv::frontend::en {

class WordSegmenter {
public:
    std::optional<Error> load(const data::GsvfFile& file);

    // wordsegment.segment(text)
    std::vector<std::string> segment(std::string_view text) const;

    // wordsegment.clean(text)
    static std::string clean(std::string_view text);

    // 供单测
    double score(std::string_view word, const std::string* previous) const;

private:
    struct SearchResult {
        double score = 0.0;
        std::vector<std::string> words;
    };
    SearchResult search(std::string_view text, std::string_view previous,
                        std::unordered_map<std::string, SearchResult>* memo) const;
    double power10(std::size_t exponent) const;

    std::unordered_map<std::string_view, double> unigrams_;
    std::unordered_map<std::string_view, double> bigrams_;
    double total_ = 1024908267229.0;
    std::size_t limit_ = 24;
};

}  // namespace gsv::frontend::en

// ============================================================================
// src/frontend/en/en_data.hpp —— 英文前端模型数据容器与加载
//
// 二进制格式见 out/models/frontend/README.md §1/§3.7（GSVF 容器）。
// 说明：所有 string_view 都指向 data::FrontendData 内部缓存的文件字节，因此
//      FrontendData 的生命周期必须长于 EnModels（集成时 Frontend 持有 data 即可）。
// ============================================================================

namespace gsv::frontend::en {

// cmudict.bin / namedict.bin 的读音表（每个词在合并后恰好 1 条读音）
class PronDict {
public:
    std::optional<Error> load(const data::GsvfFile& file);
    bool contains(std::string_view word) const;
    // 取第一个读音追加到 out；词不存在返回 false
    bool first_pron(std::string_view word, std::vector<std::string_view>* out) const;
    std::size_t size() const noexcept { return index_.size(); }

private:
    std::vector<std::string_view> phone_pool_;
    std::span<const std::uint32_t> off_;
    std::span<const std::uint32_t> ids_;
    std::unordered_map<std::string_view, std::uint32_t> index_;
};

struct HomoEntry {
    std::vector<std::string> pron1;
    std::vector<std::string> pron2;
    std::string pos1;
};

// homographs.bin：最终表（含 english.py 对 read/complex 的覆盖）
class HomographTable {
public:
    std::optional<Error> load(const data::GsvfFile& file);
    const HomoEntry* find(std::string_view word) const;

private:
    std::unordered_map<std::string_view, HomoEntry> entries_;
};

// symbols2：符号 -> id（来自生成的 symbols.hpp）
class SymbolTable {
public:
    static const SymbolTable& instance();
    bool contains(std::string_view symbol) const;
    // 不存在返回 -1
    std::int32_t id(std::string_view symbol) const;

private:
    SymbolTable();
    std::unordered_map<std::string_view, std::int32_t> ids_;
};

class EnModels {
public:
    // 从 FrontendData 加载全部 en 数据（缺失/格式错误返回 Error{code="en_data"}）
    std::optional<Error> load(const data::FrontendData& data);

    PronDict cmu;
    PronDict namedict;
    HomographTable homographs;
    PosTagger pos;
    WordSegmenter wordsegment;
    NeuralG2p neural;
    EnglishG2p g2p;
};

// 按 (data_dir, FrontendData 对象) 缓存 EnModels（进程内；同一对象只加载一次）。
// 缓存条目里的 string_view 指向该 FrontendData 持有的文件字节：FrontendData 重建后
// 会通过文件字节地址校验自动失效重载；但**调用期间** FrontendData 必须存活。
// 失败时返回 nullptr 并填充 err。
EnModels* cached_en_models(const data::FrontendData& data, std::optional<Error>* err);

}  // namespace gsv::frontend::en

// ============================================================================
// src/frontend/en/en_inflect.hpp —— inflect 7.6.0 数字读法的受控移植
//
// 只移植 GPT-SoVITS/text/en_normalization/expend.py 用到的调用组合：
//   number_to_words(num) / number_to_words(num, andword="") /
//   number_to_words(num, andword="", zero="oh", group=2) / ordinal(num|word)
// 其余参数（comma=","、decimal="point"、one="one"、threshold=None）固定为默认值。
// 与 Python 一致：数字超过 inflect 的 mill 表（12 项，~10^36）返回 Error。
// ============================================================================

namespace gsv::frontend::en {

// 对应 inflect.engine().number_to_words(num, group=group, andword=andword, zero=zero)。
// num 为十进制数字串（可带 2 字符序数后缀 st/nd/rd/th，与 expand_ordinal 的入参一致）。
std::optional<Error> inflect_number_to_words(std::string_view num, int group, std::string_view andword,
                                             std::string_view zero, std::string* out);

// 对应 inflect.engine().ordinal(num)：num 为数字串时补 "st/nd/rd/th"；
// 为英文数词串（如 "three"）时转成 third/first/...。
std::optional<Error> inflect_ordinal(std::string_view num, std::string* out);

}  // namespace gsv::frontend::en

// ============================================================================
// src/frontend/en/en_normalize.hpp —— 英文 text_normalize（english.py + expend.py）
//
// 严格复刻：
//   GPT_SoVITS/text/english.py:233-245   text_normalize（rep_map -> normalize -> 连续标点折叠）
//   GPT_SoVITS/text/en_normalization/expend.py:281-317  normalize（顺序与规则逐条照抄）
// 注意：english.py 的 rep_map 用 re.escape 把 [;:：，；] / ["’] 当成"字面串"，
//       因此实际只替换 「 ; : ， ； (等字面串) / ["’](字面串) / 。/！/？ 」——见下方实现注释。
// ============================================================================

namespace gsv::frontend::en {

// english.text_normalize(text)
std::optional<Error> text_normalize(std::string_view text, std::string* out);

// en_normalization.expend.normalize(text)（不含 rep_map 与末尾的连续标点折叠；供单测/调试）
std::optional<Error> expend_normalize(std::string_view text, std::string* out);

// english.py 的 rep_map 替换（与 Python 行为一致：把字面串当 pattern）
std::string apply_en_rep_map(std::string_view text);

// english.replace_consecutive_punctuation（注意 punctuation 为 ["!","?","…",",",".","-"]）
std::string replace_consecutive_punctuation_en(std::string_view text);

}  // namespace gsv::frontend::en

}
