// ============================================================================
// src/frontend/zh/pypinyin.hpp —— pypinyin 0.55.0 等价实现（词典 + 正向最大匹配分词）
//
// 数据：out/models/frontend/pypinyin.bin（README §3.2）
//   raw/tone3/initials/finals 四个 strpool 按 reading id 平行；
//   char_cp(u32 升序) / char_first(首读音 id)；
//   phrase(strpool，按码点序升序) / phrase_cp_off+phrase_cps / phrase_id_off+phrase_ids。
// 复刻的 Python 行为（chinese2.py / tone_sandhi.py 实际调用）：
//   * pypinyin.pinyin(s, style=TONE3, neutral_tone_with_five=True)
//       = simple_seg（按 RE_HANS 切连续汉字/非汉字）
//         -> 汉字串走 mmseg.Seg(no_non_phrases=True)（PHRASES_DICT 前缀集 + 正向最大匹配）
//         -> 命中词用 PHRASES_DICT 读音、否则用单字首读音
//         -> 非汉字串整体作为一个元素（errors='default'）
//   * pypinyin.lazy_pinyin(word, style=INITIALS/FINALS_TONE3, neutral_tone_with_five=True)
//       = 同样的分词，但每字只取首读音并转 INITIALS / FINALS_TONE3 风格。
//
// 说明：本模块只做“数据查询 + 算法复刻”，不处理 G2PW / 变调 / 儿化。
// ============================================================================
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "frontend/data/gsvf.hpp"
#include "frontend/frontend_types.hpp"
#include "frontend/zh/zh_internal.hpp"

namespace gsv::frontend::zh {

// ---------------------------------------------------------------------------
// TONE3 拼音 -> (声母, 韵母+声调) 的转换（pypinyin.contrib.tone_convert 等价）
// 仅覆盖前端实际输入：ASCII 拼音 + 末尾声调数字，例如 "yin2"、"lv4"、"er2"。
// ---------------------------------------------------------------------------

// pypinyin.contrib.tone_convert.to_initials(pinyin)（strict=True）
std::string to_initials_tone3(std::string_view pinyin);

// pypinyin.contrib.tone_convert.to_finals_tone3(pinyin, neutral_tone_with_five=True)
std::string to_finals_tone3(std::string_view pinyin);

// ---------------------------------------------------------------------------
// pypinyin 词典 + 分词
// ---------------------------------------------------------------------------
class Pypinyin {
public:
    Pypinyin() = default;

    // 从 data_dir（models/frontend）加载 pypinyin.bin。
    static std::optional<Error> load(const std::filesystem::path& data_dir, Pypinyin* out);

    // pypinyin.pinyin(text, TONE3, neutral_tone_with_five=True, errors='default'):
    // 每个汉字一个元素；每个非汉字连续段一个元素（值 = 整段文本）。
    std::optional<Error> sentence_tone3(std::string_view text, std::vector<std::string>* out) const;

    // pypinyin.lazy_pinyin(word, INITIALS, neutral_tone_with_five=True)
    std::optional<Error> lazy_initials(std::string_view word, std::vector<std::string>* out) const;

    // pypinyin.lazy_pinyin(word, FINALS_TONE3, neutral_tone_with_five=True)
    std::optional<Error> lazy_finals_tone3(std::string_view word, std::vector<std::string>* out) const;

    // 仅暴露给 checker：对一个汉字串做 mmseg 正向最大匹配分词。
    std::optional<Error> seg_phrases(std::string_view han_run, std::vector<std::string>* out) const;

    // 单字首读音的 tone3 / initials / finals_tone3（供 checker / 调试）。
    // 返回 false 表示该码点不在单字词典。
    bool char_reading(char32_t cp, std::string_view* tone3, std::string_view* initials,
                      std::string_view* finals) const;

    bool ready() const noexcept { return ready_; }

private:
    enum class Style { tone3, initials, finals_tone3 };

    // 单个词（长度为 n 的汉字串或单字）展开成每字一条读音。
    void append_word_readings(const char32_t* cps, std::size_t n, Style style,
                              std::vector<std::string>* out) const;

    // 汉字串 -> mmseg 词（输出词的下标区间）。
    void mmseg_cut(const char32_t* cps, std::size_t n, std::vector<std::pair<std::size_t, std::size_t>>* out) const;
    void append_mmseg_words(const char32_t* cps, std::size_t n, Style style,
                            std::vector<std::string>* out) const;

    // 前缀区间收窄：已知 [lo,hi) 内所有 phrase 以 prefix(长度 depth) 开头，按 cps[depth] 收窄。
    bool narrow_phrase_range(const char32_t* cps, std::size_t depth, std::size_t* lo, std::size_t* hi) const;

    std::size_t phrase_len(std::size_t idx) const noexcept { return phrase_cp_off_[idx + 1] - phrase_cp_off_[idx]; }

    int find_char_index(char32_t cp) const noexcept;
    int find_phrase(const char32_t* cps, std::size_t n) const noexcept;

    void append_single_reading(char32_t cp, Style style, std::vector<std::string>* out) const;

    data::GsvfFile file_;
    bool ready_ = false;

    std::vector<std::string_view> raw_;
    std::vector<std::string_view> tone3_;
    std::vector<std::string_view> initials_;
    std::vector<std::string_view> finals_;

    std::span<const std::uint32_t> char_cp_;
    std::span<const std::uint32_t> char_first_;

    std::span<const std::uint32_t> phrase_cp_off_;
    std::span<const std::uint32_t> phrase_cps_;
    std::span<const std::uint32_t> phrase_id_off_;
    std::span<const std::uint32_t> phrase_ids_;
    std::size_t phrase_count_ = 0;
};

}  // namespace gsv::frontend::zh
