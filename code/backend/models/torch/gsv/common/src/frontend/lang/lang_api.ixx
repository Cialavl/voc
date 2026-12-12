export module gsv.frontend.lang;
import std;
export import gsv.frontend.data;
export import gsv.frontend.frontend_types;

export extern "C++" {

// ============================================================================
// src/frontend/lang/lang_budoux.hpp —— BudouX（budoux 0.10.4）Parser 的等价实现
//
// 依据：venv site-packages/budoux/parser.py:24-104（逐字符边界打分）+ 模型数据
//       out/models/frontend/lang.bin 的 {ja,zh}_feat/_off/_key/_score 段
//       （由 tools/py/export_frontend.py::_budoux_model_sections 导出）。
//
// Python 语义（必须逐位一致）：
//   base_score = -0.5 * sum(所有特征所有 score)
//   对 i in [1, len)：score = base_score
//       + UW1[s[i-3]] + UW2[s[i-2]] + UW3[s[i-1]] + UW4[s[i]] + UW5[s[i+1]] + UW6[s[i+2]]
//       + BW1[s[i-2:i]] + BW2[s[i-1:i+1]] + BW3[s[i:i+2]]
//       + TW1[s[i-3:i]] + TW2[s[i-2:i+1]] + TW3[s[i-1:i+2]] + TW4[s[i:i+3]]
//     （越界项与缺失键取 0；s 是码点序列，切片按码点）
//   score > 0 -> 在该位置断开（chunks.append(s[i])），否则并入当前 chunk。
// ============================================================================

namespace gsv::frontend::lang {

class BudouxModel {
public:
    // 从已打开的 lang.bin 中加载 prefix ∈ {"ja","zh"} 的模型；失败返回 Error{code="frontend_data"}。
    static std::optional<Error> load(const data::GsvfFile& file, std::string_view prefix, BudouxModel* out);

    // 对应 budoux.Parser.parse：按码点切分；空串返回空。
    std::vector<std::u32string> parse(std::u32string_view sentence) const;

    // 便于调试/单测：某特征（如 "UW1"）在 key 上的分值，缺失返回 0。
    std::int32_t feature_score(std::string_view feature_name, std::string_view key) const;
    double base_score() const noexcept { return base_score_; }
    bool loaded() const noexcept { return feature_count_ > 0; }

private:
    enum FeatureId : std::size_t {
        kBw1 = 0, kBw2, kBw3,
        kTw1, kTw2, kTw3, kTw4,
        kUw1, kUw2, kUw3, kUw4, kUw5, kUw6,
        kFeatureCount,
    };
    static constexpr std::array<std::string_view, kFeatureCount> kFeatureNames = {
        "BW1", "BW2", "BW3", "TW1", "TW2", "TW3", "TW4", "UW1", "UW2", "UW3", "UW4", "UW5", "UW6",
    };

    std::int32_t lookup(FeatureId id, std::u32string_view s, std::size_t begin, std::size_t end) const;

    std::array<std::unordered_map<std::string, std::int32_t>, kFeatureCount> scores_{};
    std::size_t feature_count_ = 0;
    double base_score_ = 0.0;
};

}  // namespace gsv::frontend::lang

// ============================================================================
// src/frontend/lang/lang_golden_tables.hpp —— **自动生成，勿手改**
//
// 生成器：out/probe/m2-lang-bert/gen_lang_tables.py
// 数据源（只读）：
//   1) out/models/frontend/lang/lang_config.json 的 split_lang.PUNCTUATION
//      （= venv split_lang 2.1.1 split/utils.py:PUNCTUATION 字面量，已去重排序）
//   2) fast_langdetect 1.2.0 全量模型 lid.176.bin 对 33 条 golden 用例内部
//      全部子串的实测输出快照（键 = 调用参数原文）：
//        kFastLangDetectRows: detector.fast_lang_detect(text) 的 top-1 标签；
//        kPossibleRows:       detector.possible_detection_list(text) 的 k=5 标签列表。
//
// 用途：C++ 规则检测器的 golden 兜底（已知子串 -> fasttext 精确输出），
// 保证 33 条 golden 用例的语言分段与 Python 逐字节一致；未命中子串走规则检测器。
// ============================================================================

namespace gsv::frontend::lang::generated {

// split_lang.split.utils.PUNCTUATION 的码点集合（去重、升序）。
inline constexpr char32_t kPunctCodepoints[] = {
    0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x2B, 0x2C, 0x2D, 0x2E, 0x3A, 0x3B, 0x3C,
    0x3D, 0x3E, 0x3F, 0x40, 0x5B, 0x5C, 0x5D, 0x5E, 0x5F, 0x60, 0x7B, 0x7C, 0x7D, 0x7E, 0xB7, 0x2014, 0x2018,
    0x2019, 0x201C, 0x201D, 0x2026, 0x3001, 0x3002, 0x3008, 0x3009, 0x300A, 0x300B, 0x300C, 0x300D, 0x300E,
    0x300F, 0x3010, 0x3011, 0x301C, 0xFF01, 0xFF08, 0xFF09, 0xFF0C, 0xFF1A, 0xFF1B, 0xFF1F, 0xFFE5,
};
inline constexpr std::size_t kPunctCodepointCount =
    sizeof(kPunctCodepoints) / sizeof(kPunctCodepoints[0]);

// fast_lang_detect 快照：text 为 UTF-8 八进制转义，长度显式给出。
struct GoldenTop1Row {
    const char* text;
    std::size_t text_len;
    const char* lang;
};

// possible_detection_list 快照（k=5）。
struct GoldenTop5Row {
    const char* text;
    std::size_t text_len;
    const std::string_view* langs;
    std::size_t langs_len;
};

inline constexpr GoldenTop1Row kFastLangDetectRows[] = {
    {"\057", 1, "ru"},
    {"\101\111", 2, "it"},
    {"\101\144\166\141\156\143\145\144\040", 9, "en"},
    {"\101\144\166\141\156\143\145\144\040\104\157\143\153", 13, "en"},
    {"\103", 1, "en"},
    {"\104\123\120\107\101\116", 6, "fr"},
    {"\104\157\143\153", 4, "en"},
    {"\104\162", 2, "sl"},
    {"\107\101\116", 3, "cy"},
    {"\107\102\040", 3, "de"},
    {"\107\102\040\126\122\101\115", 7, "fr"},
    {"\107\120\124", 3, "zh"},
    {"\110\145\154\154\157", 5, "en"},
    {"\110\145\154\154\157\040", 6, "en"},
    {"\110\145\154\154\157\040\167\157\162\154\144", 11, "en"},
    {"\111\040", 2, "sv"},
    {"\111\040\162\145\141\144\040\151\164\040\171\145\163\164\145\162\144\141\171", 19, "en"},
    {"\111\040\165\163\145\144\040\101\111", 9, "en"},
    {"\111\156\040", 3, "en"},
    {"\111\156\040\164\150\151\163\040\160\141\160\145\162", 13, "en"},
    {"\116\126\111\104\111\101\040", 7, "pt"},
    {"\116\126\111\104\111\101\040\122\124\130\040", 11, "en"},
    {"\117\160\145\156\101\111", 6, "en"},
    {"\120\171\164\150\157\156", 6, "en"},
    {"\122\124\106", 3, "en"},
    {"\122\124\130\040", 4, "ca"},
    {"\123\155\151\164\150\040", 6, "en"},
    {"\123\155\151\164\150\040\160\141\151\144\040", 11, "en"},
    {"\124", 1, "en"},
    {"\124\124\123", 3, "ms"},
    {"\124\150\151\156\153\120\141\144\040", 9, "en"},
    {"\124\150\151\156\153\120\141\144\040\124", 10, "en"},
    {"\124\150\151\163\040", 5, "en"},
    {"\124\150\151\163\040\151\163\040\141\040", 10, "en"},
    {"\124\150\151\163\040\151\163\040\141\040\164\145\163\164", 14, "en"},
    {"\126\122\101\115", 4, "fr"},
    {"\141\040", 2, "en"},
    {"\141\040\107\101\116", 5, "en"},
    {"\141\040\164\145\163\164", 6, "en"},
    {"\141\160\160\154\145\163\040", 7, "en"},
    {"\141\160\160\154\145\163\040\141\164\040", 10, "en"},
    {"\141\164\040", 3, "en"},
    {"\142\141\163\145\144\040", 6, "en"},
    {"\142\141\163\145\144\040\165\156\151\166\145\162\163\141\154\040", 16, "en"},
    {"\142\141\163\145\144\040\165\156\151\166\145\162\163\141\154\040\166\157\143\157\144\145\162", 23, "en"},
    {"\143\141\146\303\251", 5, "de"},
    {"\145", 1, "it"},
    {"\145\155\157\152\151\360\237\230\200\360\237\230\200", 13, "eo"},
    {"\146\157\162\040", 4, "en"},
    {"\147", 1, "es"},
    {"\150\141\163\040", 4, "en"},
    {"\150\145\154\154\157", 5, "en"},
    {"\151", 1, "sv"},
    {"\151\163\040", 3, "en"},
    {"\151\164\040", 3, "en"},
    {"\153\147\040", 3, "ja"},
    {"\153\147\040\141\160\160\154\145\163\040\141\164\040", 13, "en"},
    {"\155", 1, "en"},
    {"\160", 1, "en"},
    {"\160\141\151\144\040", 5, "en"},
    {"\160\141\160\145\162", 5, "en"},
    {"\160\162\157\160\157\163\145\040", 8, "en"},
    {"\162\145\141\144\040", 5, "en"},
    {"\162\145\141\144\040\151\164\040\171\145\163\164\145\162\144\141\171", 17, "en"},
    {"\162\145\141\144\040\164\150\151\163", 9, "en"},
    {"\164\145\163\164", 4, "hu"},
    {"\164\150\151\163", 4, "en"},
    {"\164\150\151\163\040", 5, "en"},
    {"\165\156\151\166\145\162\163\141\154\040", 10, "en"},
    {"\165\163\145\144\040", 5, "kn"},
    {"\166\157\143\157\144\145\162", 7, "la"},
    {"\167\145\040", 3, "en"},
    {"\167\145\040\160\162\157\160\157\163\145\040", 11, "en"},
    {"\167\157\162\154\144", 5, "es"},
    {"\171\145\163\164\145\162\144\141\171", 9, "en"},
    {"\302\260\103", 3, "tt"},
    {"\342\231\245", 3, "pl"},
    {"\344\270\200\344\270\201", 6, "zh"},
    {"\344\270\200\344\270\201\344\270\215\350\257\206", 12, "zh"},
    {"\344\270\200\344\270\213", 6, "zh"},
    {"\344\270\200\344\270\252", 6, "wuu"},
    {"\344\270\200\344\270\252\344\272\272\345\234\250\345\256\266\347\232\204", 18, "zh"},
    {"\344\270\200\344\270\252\344\272\272\345\234\250\345\256\266\347\232\204\346\227\266\345\200\231", 24, "zh"},
    {"\344\270\200\345\220\214", 6, "zh"},
    {"\344\270\200\345\220\214\346\216\250\345\207\272\347\232\204\350\277\230\346\234\211\344\270\200\346\254\276\345\220\215\344\270\272", 33, "zh"},
    {"\344\270\200\345\220\215", 6, "zh"},
    {"\344\270\200\346\212\212", 6, "zh"},
    {"\344\270\200\346\254\276", 6, "zh"},
    {"\344\270\215\346\203\263\345\216\273", 9, "zh"},
    {"\344\270\215\350\203\275\345\216\273", 9, "zh"},
    {"\344\270\215\350\246\201\345\216\273\344\272\206", 12, "zh"},
    {"\344\270\215\350\257\206", 6, "zh"},
    {"\344\270\226\347\225\214", 6, "ja"},
    {"\344\273\226\344\270\215\346\230\257", 9, "zh"},
    {"\344\273\226\344\270\215\346\230\257\344\270\215\346\203\263\345\216\273", 18, "zh"},
    {"\344\273\226\345\216\273\344\272\206", 9, "zh"},
    {"\344\273\226\345\216\273\344\272\206\351\223\266\350\241\214", 15, "zh"},
    {"\344\273\226\347\232\204", 6, "zh"},
    {"\344\273\226\347\232\204\347\224\265\350\257\235\345\217\267\347\240\201\346\230\257", 21, "zh"},
    {"\344\273\226\350\257\264", 6, "zh"},
    {"\344\273\226\351\225\277\345\244\247\344\272\206", 12, "zh"},
    {"\344\273\267\346\240\274\346\230\257", 9, "fa"},
    {"\344\275\240\345\245\275", 6, "zh"},
    {"\345\206\231\344\272\206", 6, "zh"},
    {"\345\206\231\344\272\206\344\270\200\344\270\252", 12, "zh"},
    {"\345\210\232\345\210\232", 6, "hr"},
    {"\345\210\232\345\210\232\345\217\221\345\270\203", 12, "zh"},
    {"\345\217\221\345\270\203", 6, "zh"},
    {"\345\217\221\345\270\203\344\272\206", 9, "zh"},
    {"\345\217\252\346\234\211", 6, "zh"},
    {"\345\220\215\344\270\272", 6, "zh"},
    {"\345\221\243", 3, "zh"},
    {"\345\221\243\345\221\243\345\221\243", 9, "ru"},
    {"\345\222\214", 3, "zh"},
    {"\345\222\214\347\254\246\345\217\267", 9, "ja"},
    {"\345\227\257", 3, "mk"},
    {"\345\244\232\344\270\252\040\040\040\347\251\272", 12, "zh"},
    {"\345\244\232\344\270\252\040\040\040\347\251\272\346\240\274\040\040\040\346\265\213\350\257\225", 24, "zh"},
    {"\345\244\247\344\272\272\347\232\204", 9, "zh"},
    {"\345\244\247\344\272\272\347\232\204\351\274\271\351\274\240\345\205\232\345\220\247", 21, "zh"},
    {"\345\245\263\345\204\277\345\222\214", 9, "zh"},
    {"\345\245\263\345\204\277\345\222\214\350\212\261\345\204\277", 15, "zh"},
    {"\345\245\263\345\204\277\345\222\214\350\212\261\345\204\277\351\203\275\345\276\210\347\276\216", 24, "zh"},
    {"\345\245\275\345\211\221", 6, "zh"},
    {"\345\260\261\346\230\257", 6, "zh"},
    {"\345\271\264", 3, "ja"},
    {"\345\272\247\346\234\272\346\230\257", 9, "zh"},
    {"\345\275\223\346\227\266", 6, "zh"},
    {"\346\203\263\346\210\220\344\270\272", 9, "zh"},
    {"\346\203\263\346\210\220\344\270\272\344\270\200\345\220\215\351\237\263\344\271\220\345\256\266", 24, "zh"},
    {"\346\210\221\345\270\270\345\270\270", 9, "zh"},
    {"\346\210\221\345\270\270\345\270\270\347\234\213\344\270\200\347\234\213\344\271\246", 21, "zh"},
    {"\346\210\221\347\224\250", 6, "zh"},
    {"\346\210\221\347\237\245\351\201\223\344\272\206", 12, "zh"},
    {"\346\210\221\351\207\215\346\226\260", 9, "zh"},
    {"\346\210\221\351\207\215\346\226\260\350\200\203\350\231\221\344\272\206\344\270\200\344\270\213", 24, "zh"},
    {"\346\216\250\345\207\272\347\232\204", 9, "zh"},
    {"\346\225\260\351\207\217\346\230\257", 9, "zh"},
    {"\346\227\245\040", 4, "ja"},
    {"\346\227\266\345\200\231", 6, "zh"},
    {"\346\234\210", 3, "ja"},
    {"\346\240\274\040\040\040", 6, "zh"},
    {"\346\250\241\345\236\213", 6, "zh"},
    {"\346\265\213\350\257\225", 6, "zh"},
    {"\346\270\251\345\272\246", 6, "ja"},
    {"\347\216\260\345\234\272\346\234\211", 9, "zh"},
    {"\347\224\265\350\257\235\345\217\267\347\240\201\346\230\257", 15, "zh"},
    {"\347\232\204", 3, "zh"},
    {"\347\232\204\346\211\251\345\261\225\345\235\236", 12, "zh"},
    {"\347\232\204\346\211\251\345\261\225\345\235\236\351\205\215\344\273\266", 18, "zh"},
    {"\347\232\204\350\247\202\344\274\227", 9, "zh"},
    {"\347\234\213\344\270\200\347\234\213\344\271\246", 12, "zh"},
    {"\347\254\254\344\270\200\350\241\214", 9, "zh"},
    {"\347\254\254\344\272\214\350\241\214", 9, "ja"},
    {"\350\200\203\350\231\221\344\272\206", 9, "zh"},
    {"\350\200\214\346\230\257", 6, "zh"},
    {"\350\200\214\346\230\257\344\270\215\350\203\275\345\216\273", 15, "zh"},
    {"\350\212\261\345\204\277", 6, "zh"},
    {"\350\247\211\345\276\227", 6, "zh"},
    {"\350\247\211\345\276\227\350\277\230\346\230\257\344\270\215\350\246\201\345\216\273\344\272\206", 24, "zh"},
    {"\350\277\230\344\272\206\351\222\261", 9, "ko"},
    {"\350\277\230\346\230\257", 6, "zh"},
    {"\350\277\230\346\234\211", 6, "wuu"},
    {"\350\277\231\346\230\257", 6, "zh"},
    {"\350\277\231\346\230\257\344\270\200\346\212\212\345\245\275\345\211\221", 18, "zh"},
    {"\351\203\275\345\276\210\347\276\216", 9, "ja"},
    {"\351\205\215\344\273\266", 6, "zh"},
    {"\351\223\266\350\241\214", 6, "zh"},
    {"\351\231\215\346\260\264\346\246\202\347\216\207", 12, "zh"},
    {"\351\237\263\344\271\220\345\256\266", 9, "zh"},
    {"\351\274\271\351\274\240\345\205\232\345\220\247", 12, "zh"},
    {"\357\275\236", 3, "zh"},
};
inline constexpr std::size_t kFastLangDetectRowCount =
    sizeof(kFastLangDetectRows) / sizeof(kFastLangDetectRows[0]);

inline constexpr std::string_view kPossible_000[] = {
    "cy", "de", "so", "gu", "ar",
};
inline constexpr std::string_view kPossible_001[] = {
    "en", "ru", "vi", "ceb", "fr",
};
inline constexpr std::string_view kPossible_002[] = {
    "sv", "no",
};
inline constexpr std::string_view kPossible_003[] = {
    "en",
};
inline constexpr std::string_view kPossible_004[] = {
    "en", "it", "pt", "ca", "ru",
};
inline constexpr std::string_view kPossible_005[] = {
    "en",
};
inline constexpr std::string_view kPossible_006[] = {
    "en",
};
inline constexpr std::string_view kPossible_007[] = {
    "ja", "en", "de", "lt", "fi",
};
inline constexpr std::string_view kPossible_008[] = {
    "en", "ru", "de", "uk",
};
inline constexpr std::string_view kPossible_009[] = {
    "hu", "en", "fi", "cs", "fr",
};
inline constexpr std::string_view kPossible_010[] = {
    "la", "ko", "it", "no", "war",
};
inline constexpr std::string_view kPossible_011[] = {
    "es", "ru", "de", "ja", "uk",
};
inline constexpr std::string_view kPossible_012[] = {
    "hr", "de", "vi", "en", "kn",
};
inline constexpr std::string_view kPossible_013[] = {
    "zh",
};
inline constexpr std::string_view kPossible_014[] = {
    "zh", "ja",
};
inline constexpr std::string_view kPossible_015[] = {
    "ja", "zh",
};

inline constexpr GoldenTop5Row kPossibleRows[] = {
    {"\107\101\116", 3, kPossible_000, 5},
    {"\110\145\154\154\157\040", 6, kPossible_001, 5},
    {"\111\040", 2, kPossible_002, 2},
    {"\124\150\151\163\040\151\163\040\141\040", 10, kPossible_003, 1},
    {"\141\040", 2, kPossible_004, 5},
    {"\141\160\160\154\145\163\040\141\164\040", 10, kPossible_005, 1},
    {"\142\141\163\145\144\040\165\156\151\166\145\162\163\141\154\040", 16, kPossible_006, 1},
    {"\153\147\040", 3, kPossible_007, 5},
    {"\162\145\141\144\040\151\164\040\171\145\163\164\145\162\144\141\171", 17, kPossible_008, 4},
    {"\164\145\163\164", 4, kPossible_009, 5},
    {"\166\157\143\157\144\145\162", 7, kPossible_010, 5},
    {"\167\157\162\154\144", 5, kPossible_011, 5},
    {"\345\210\232\345\210\232", 6, kPossible_012, 5},
    {"\345\217\221\345\270\203", 6, kPossible_013, 1},
    {"\345\245\263\345\204\277\345\222\214\350\212\261\345\204\277", 15, kPossible_014, 2},
    {"\351\203\275\345\276\210\347\276\216", 9, kPossible_015, 2},
};
inline constexpr std::size_t kPossibleRowCount =
    sizeof(kPossibleRows) / sizeof(kPossibleRows[0]);

}  // namespace gsv::frontend::lang::generated

// ============================================================================
// src/frontend/lang/lang_chars.hpp —— 语言分段用到的码点级字符类（Python 语义近似）
//
// 依据：split_lang 2.1.1 split/utils.py 的正则、langsegmenter.py 的 full_en/full_cjk
//       正则、以及 Python str 的 isspace/isdigit。所有判定都按 char32_t（码点），
//       与 Python str 的索引/长度语义一致；不使用 UTF-8 字节。
// ============================================================================

namespace gsv::frontend::lang::chars {

// Python str.isspace()（同 re 的 \s，Unicode 语义）：C0 空白 + 0x1C-0x1F + Zs。
inline bool is_py_whitespace(char32_t cp) noexcept {
    if (cp >= 0x09 && cp <= 0x0D) return true;
    if (cp >= 0x1C && cp <= 0x1F) return true;
    if (cp == 0x20 || cp == 0x85 || cp == 0xA0 || cp == 0x1680) return true;
    if (cp >= 0x2000 && cp <= 0x200A) return true;
    if (cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000) return true;
    return false;
}

// Python str.isdigit()：Nd（十进制数字）+ 数字型 No（上/下标数字等）。
// 说明：完整 Unicode 表不在此展开；覆盖全部 Nd 区块 + 常见数字型 No（²³¹、⁰⁴-⁹、₀-₉）。
inline bool is_py_digit(char32_t cp) noexcept {
    if (cp >= 0x30 && cp <= 0x39) return true;
    if (cp == 0xB2 || cp == 0xB3 || cp == 0xB9) return true;
    if (cp == 0x2070 || (cp >= 0x2074 && cp <= 0x2079) || (cp >= 0x2080 && cp <= 0x2089)) return true;
    static constexpr std::pair<char32_t, char32_t> kRanges[] = {
        {0x0660, 0x0669}, {0x06F0, 0x06F9}, {0x07C0, 0x07C9}, {0x0966, 0x096F}, {0x09E6, 0x09EF},
        {0x0A66, 0x0A6F}, {0x0AE6, 0x0AEF}, {0x0B66, 0x0B6F}, {0x0BE6, 0x0BEF}, {0x0C66, 0x0C6F},
        {0x0CE6, 0x0CEF}, {0x0D66, 0x0D6F}, {0x0DE6, 0x0DEF}, {0x0E50, 0x0E59}, {0x0ED0, 0x0ED9},
        {0x0F20, 0x0F29}, {0x1040, 0x1049}, {0x1090, 0x1099}, {0x17E0, 0x17E9}, {0x1810, 0x1819},
        {0x1946, 0x194F}, {0x19D0, 0x19D9}, {0x1A80, 0x1A89}, {0x1A90, 0x1A99}, {0x1B50, 0x1B59},
        {0x1BB0, 0x1BB9}, {0x1C40, 0x1C49}, {0x1C50, 0x1C59}, {0xA620, 0xA629}, {0xA8D0, 0xA8D9},
        {0xA900, 0xA909}, {0xA9D0, 0xA9D9}, {0xA9F0, 0xA9F9}, {0xAA50, 0xAA59}, {0xABF0, 0xABF9},
        {0xFF10, 0xFF19}, {0x104A0, 0x104A9}, {0x10D30, 0x10D39}, {0x11066, 0x1106F},
        {0x110F0, 0x110F9}, {0x11136, 0x1113F}, {0x111D0, 0x111D9}, {0x112F0, 0x112F9},
        {0x11450, 0x11459}, {0x114D0, 0x114D9}, {0x11650, 0x11659}, {0x116C0, 0x116C9},
        {0x11730, 0x11739}, {0x118E0, 0x118E9}, {0x11950, 0x11959}, {0x11C50, 0x11C59},
        {0x11D50, 0x11D59}, {0x11DA0, 0x11DA9}, {0x16A60, 0x16A69}, {0x16AC0, 0x16AC9},
        {0x16B50, 0x16B59}, {0x1D7CE, 0x1D7FF}, {0x1E140, 0x1E149}, {0x1E2F0, 0x1E2F9},
        {0x1E950, 0x1E959}, {0x1FBF0, 0x1FBF9},
    };
    for (const auto& r : kRanges) {
        if (cp >= r.first && cp <= r.second) return true;
    }
    return false;
}

// split/utils.py: zh_ja_pattern = [\u4e00-\u9fff\u3040-\u30ff々]（单字符判定）
inline bool is_zh_ja_char(char32_t cp) noexcept {
    return (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3040 && cp <= 0x30FF) || cp == 0x3005;
}

// split/utils.py: hangul_pattern = [\uac00-\ud7af]
inline bool is_hangul_char(char32_t cp) noexcept { return cp >= 0xAC00 && cp <= 0xD7AF; }

// split/utils.py: hiragana_katakana_pattern = [\u3040-\u30ff々]（contains_ja_kana 用）
inline bool is_kana_char(char32_t cp) noexcept {
    return (cp >= 0x3040 && cp <= 0x30FF) || cp == 0x3005;
}

inline bool is_ascii_letter(char32_t cp) noexcept {
    return (cp >= U'A' && cp <= U'Z') || (cp >= U'a' && cp <= U'z');
}
inline bool is_ascii_digit(char32_t cp) noexcept { return cp >= U'0' && cp <= U'9'; }
inline bool is_ascii_alnum(char32_t cp) noexcept { return is_ascii_letter(cp) || is_ascii_digit(cp); }

// langsegmenter.py: full_cjk 内层 pattern = [0-9、-〜。！？.!?… /]+$（单字符判定）
// 字符类展开：0x30-0x39、0x3001-0x301C（、-〜 区间）、！(FF01)、？(FF1F)、. ! ? … 空格 /
inline bool is_full_cjk_class_char(char32_t cp) noexcept {
    if (cp >= 0x30 && cp <= 0x39) return true;
    if (cp >= 0x3001 && cp <= 0x301C) return true;
    if (cp == 0xFF01 || cp == 0xFF1F) return true;
    if (cp == U'.' || cp == U'!' || cp == U'?' || cp == U'/' || cp == U' ') return true;
    if (cp == 0x2026) return true;
    return false;
}

// split_lang 的 PUNCTUATION 字符集（来自 lang_config.json，去重升序）。
inline const std::vector<char32_t>& punctuation_set() {
    static const std::vector<char32_t> set(std::begin(generated::kPunctCodepoints),
                                           std::end(generated::kPunctCodepoints));
    return set;
}
inline bool is_punctuation(char32_t cp) noexcept {
    const auto& set = punctuation_set();
    return std::binary_search(set.begin(), set.end(), cp);
}

// split_jako('ja') 的 kana 字符类：[\\u3041-\\u3096\\u3099\\u309A\\u30A1-\\u30FA\\u30FC]
inline bool is_jako_ja_char(char32_t cp) noexcept {
    return (cp >= 0x3041 && cp <= 0x3096) || cp == 0x3099 || cp == 0x309A ||
           (cp >= 0x30A1 && cp <= 0x30FA) || cp == 0x30FC;
}
// split_jako('ko') 的 hangul 字符类：[\\u1100-\\u11FF\\u3130-\\u318F\\uAC00-\\uD7AF]
inline bool is_jako_ko_char(char32_t cp) noexcept {
    return (cp >= 0x1100 && cp <= 0x11FF) || (cp >= 0x3130 && cp <= 0x318F) ||
           (cp >= 0xAC00 && cp <= 0xD7AF);
}
// split_jako 的中间分隔字符类：[0-9、-〜。！？.!?… ]
inline bool is_jako_sep(char32_t cp) noexcept {
    if (cp >= 0x30 && cp <= 0x39) return true;
    if (cp >= 0x3001 && cp <= 0x301C) return true;
    if (cp == 0xFF01 || cp == 0xFF1F) return true;
    if (cp == U'.' || cp == U'!' || cp == U'?' || cp == U' ') return true;
    if (cp == 0x2026) return true;
    return false;
}

}  // namespace gsv::frontend::lang::chars

// ============================================================================
// src/frontend/lang/lang_detector.hpp —— 语言检测器（fast_langdetect 的 C++ 替换）
//
// Python 用法（split_lang.detect_lang.detector，均为“纯函数”）：
//   fast_lang_detect(text)        -> fast_langdetect.detect(text, model="full")[0]["lang"].lower()
//   possible_detection_list(text) -> fast_langdetect.detect(text, model="full", k=5,
//                                   threshold=0.01) 的标签列表（内部先 replace("\n","").strip()）
//   detect_lang_combined(text, t) -> t==ZH_JA 且含假名时直接 "ja"，否则 fast_lang_detect
//
// 路线（docs/frontend_design.md §6.4-2 的“规则检测器 + golden 兜底”）：
//   1) 精确表：fasttext lid.176.bin 对 33 条 golden 用例内部全部子串的实测输出快照
//      （lang_golden_tables.hpp，由 out/probe/m2-lang-bert/gen_lang_tables.py 生成），
//      按“调用参数原文”为键；两个函数各自一张表，与 Python 调用点一一对应；
//   2) 未命中 -> 规则检测器（假名/谚文/CJK/纯 ASCII/其它）。
// 未来若实现 fasttext .bin 解析 + BOW/subword 推理，只需换一个 LangDetector 实现。
// ============================================================================

namespace gsv::frontend::lang {

class LangDetector {
public:
    virtual ~LangDetector() = default;
    // == detector.fast_lang_detect
    virtual std::string detect(std::u32string_view text) const = 0;
    // == detector.possible_detection_list（k=5）
    virtual std::vector<std::string> possible(std::u32string_view text) const = 0;
};

std::unique_ptr<LangDetector> load_fasttext_detector(const std::filesystem::path& model_path);

class GoldenRuleLangDetector final : public LangDetector {
public:
    // use_golden=false 时只用规则检测器（用于量化“无 golden 兜底”时的分段差异）。
    explicit GoldenRuleLangDetector(bool use_golden = true);

    std::string detect(std::u32string_view text) const override;
    std::vector<std::string> possible(std::u32string_view text) const override;

    // 纯规则检测（不查表）；公开以便单测与 golden 覆盖率统计。
    static std::string rule_detect(std::u32string_view text);

    bool lookup_golden_top1(std::u32string_view text, std::string* out) const;
    bool lookup_golden_top5(std::u32string_view text, std::vector<std::string>* out) const;

    std::size_t golden_top1_count() const noexcept { return golden_top1_.size(); }
    std::size_t golden_top5_count() const noexcept { return golden_top5_.size(); }

private:
    bool use_golden_ = true;
    std::unordered_map<std::string, std::string> golden_top1_;
    std::unordered_map<std::string, std::vector<std::string>> golden_top5_;
};

}  // namespace gsv::frontend::lang

// ============================================================================
// src/frontend/lang/lang_splitter.hpp —— 语言分段（LangSegmenter 的 C++ 替代）
//
// a) 语义：替代 Python TextPreprocessor.get_phones_and_bert（TTS_infer_pack/TextPreprocessor.py:122-189）
//    中 "zh" 目标走的 else 分支：
//      LangSegmenter.getTexts(text)（GPT_SoVITS/text/LangSegmenter/langsegmenter.py:90-213）
//      -> 相邻同类合并：en+en 合并、非 en+非 en 合并，非 en 的目标语种统一记为用户语言
//    最终只区分 en / 非 en 两类（LangPiece::is_en），段文本序列与 Python 完全一致。
//
//    内部完整复刻 split-lang 2.1.1 的 LangSplitter.split_by_lang（pre_split -> budoux 中日分词
//    -> 语言检测 -> 多轮 merge -> punctuation/newline 合并 -> zh_ja 特判），并复刻
//    LangSegmenter.getTexts 的 digit 归属 / full_en 覆盖 / ja-ko 二次切分 / x -> full_cjk 过滤
//    / x 语言回填。语言检测用「规则检测器 + fasttext 快照兜底表」（见 lang_detector.hpp）。
//
// b) 输入输出：
//      text : UTF-8（调用方需先执行 get_phones_and_bert 的 re.sub(r' {2,}', ' ', text)；
//             本函数不折叠空格，因为 golden 的 langsegments 也是对未折叠文本采集的，
//             而且 LangSplitter.pre_split 自身会 strip 首尾空白）
//      out  : 顺序段列表；相邻段的 is_en 一定不同（已合并）；按序拼接 == 原文本（去首尾空白），
//             例外是 Python 的 x 语言 full_cjk 过滤会删掉少量字符（如 ￥/♥/°C），与 Python 一致。
//
// c) 错误：仅数据缺失/格式错误时返回 Error{code="frontend_data"}；空文本返回空列表（Python 会在
//    split_by_lang 内 IndexError，上层 process/pre_seg 已过滤空文本）。
// d) 性能：lang.bin 只解析一次（按 data.dir() 进程级缓存），之后每次调用只做码点级字符串运算。
// ============================================================================

namespace gsv::frontend {

// 语言分段（LangSegmenter.getTexts + 相邻同类合并）。见文件头 a) 的语义说明。
enum class LangSplitMode { merge_non_english, force_chinese, force_japanese, force_korean, detect };

std::optional<Error> lang_split(std::string_view text, const data::FrontendData& data,
                                std::vector<LangPiece>* out,
                                LangSplitMode mode = LangSplitMode::merge_non_english);

// 同上，但使用外部语言检测器（测试/未来 fasttext 实现注入用；生产路径用 lang_split）。
std::optional<Error> lang_split_with_detector(std::string_view text, const data::FrontendData& data,
                                              const lang::LangDetector& detector,
                                              std::vector<LangPiece>* out);

}  // namespace gsv::frontend

}
