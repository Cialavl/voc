// ============================================================================
// src/frontend/zh/jieba.hpp —— jieba-fast 0.53 等价实现（cut / cut_for_search / posseg.lcut）
//
// 数据：out/models/frontend/jieba/{dict.bin,hmm.bin,posseg.bin}（README §3.4）
// 需要逐位复刻的 Python 行为（out/models/frontend/jieba/config.json）：
//   * jieba_fast.Tokenizer.cut(sentence, HMM=True)
//       re_han_default 分块；块内 __cut_DAG：DAG(最多 12 个终点) + 动态规划 route
//       （jieba-fast C++ ext：并列取较小 x）+ 连续单字 buf（len>1 且 FREQ.get(buf) 为假 -> finalseg HMM）；
//       非块：re_skip_default 切分，分隔符原样输出，其余逐字符输出。
//   * jieba_fast.Tokenizer.cut_for_search：len>2 输出 FREQ 命中的 2-gram，len>3 输出 3-gram，再输出词本身。
//   * jieba_fast.posseg.POSTokenizer.lcut：re_han_internal 分块 + 用 Python 版 get_DAG/calc
//       （无 12 上限、并列取较大 x）+ word_tag_tab（dict.txt 第 3 列）+ __cut_detail + 256 combo Viterbi。
// ============================================================================
#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "frontend/data/gsvf.hpp"
#include "frontend/frontend_types.hpp"
#include "frontend/zh/zh_internal.hpp"

namespace gsv::frontend::zh {

// posseg 的 (word, pos)；pos 为 "x" 表示未知（与 Python word_tag_tab.get(word, 'x') 一致）。
struct WordPos {
    std::string word;
    std::string pos;
};

class Jieba {
public:
    Jieba() = default;

    static std::optional<Error> load(const std::filesystem::path& data_dir, Jieba* out);

    // jieba_fast.Tokenizer.cut(sentence, HMM=True)
    std::optional<Error> cut(std::string_view text, std::vector<std::string>* out) const;

    // jieba_fast.Tokenizer.cut_for_search(word, HMM=True)
    std::optional<Error> cut_for_search(std::string_view word, std::vector<std::string>* out) const;

    // jieba_fast.posseg.lcut(sentence, HMM=True)
    std::optional<Error> posseg_lcut(std::string_view text, std::vector<WordPos>* out) const;

    bool ready() const noexcept { return ready_; }

private:
    // ---- dict.bin ----
    std::int64_t find_word(const char32_t* cps, std::size_t n) const noexcept;
    bool freq_truthy(const char32_t* cps, std::size_t n) const noexcept;
    int compare_word(std::size_t idx, const char32_t* cps, std::size_t n) const noexcept;
    std::uint32_t freq_at(std::size_t idx) const noexcept { return freq_[idx]; }
    int tag_of_word(std::int64_t word_idx) const noexcept;  // -1 = 无 POS
    std::string_view tag_text(int tag_id) const noexcept;
    std::optional<Error> build_word_tag_map();

    // ---- 分词（jieba 主切） ----
    void cut_dag_block(const char32_t* cps, std::size_t n, std::vector<std::string>* out) const;
    void flush_single_buf(const std::vector<char32_t>& buf, std::vector<std::string>* out) const;
    void finalseg_cut(const char32_t* cps, std::size_t n, std::vector<std::string>* out) const;
    void finalseg_hmm_cut(const char32_t* cps, std::size_t n, std::vector<std::string>* out) const;
    std::vector<char> hmm_viterbi(const char32_t* obs, std::size_t n) const;
    // jieba-fast C++ ext _get_DAG_and_calc：DAG 每行最多 12 项，并列取较小 x
    std::vector<std::uint32_t> route_dag_capped(const char32_t* cps, std::size_t n) const;

    // ---- posseg ----
    void posseg_cut_block(const char32_t* cps, std::size_t n, std::vector<WordPos>* out) const;
    void posseg_cut_detail(const char32_t* cps, std::size_t n, std::vector<WordPos>* out) const;
    void posseg_cut_hmm(const char32_t* cps, std::size_t n, std::vector<WordPos>* out) const;
    // Python 版 get_DAG + calc（无上限，并列取较大 x）
    std::vector<std::uint32_t> route_dag_python(const char32_t* cps, std::size_t n) const;
    std::vector<std::uint16_t> posseg_viterbi(const char32_t* obs, std::size_t n) const;
    bool combo_has_trans(std::uint16_t combo) const noexcept { return trans_len_[combo] != 0; }
    double posseg_emit(std::uint16_t combo, char32_t cp) const noexcept;
    std::span<const std::uint16_t> char_states(char32_t cp) const noexcept;
    std::string_view posseg_tag(std::uint16_t combo) const noexcept;
    char posseg_state(std::uint16_t combo) const noexcept;

    std::string tag_for_token(const char32_t* cps, std::size_t n) const;

    data::GsvfFile file_;
    bool ready_ = false;

    // dict
    std::vector<std::string_view> word_pool_;
    std::span<const std::uint32_t> word_cp_off_;
    std::span<const std::uint32_t> word_cps_;
    std::span<const std::uint32_t> freq_;
    std::size_t word_count_ = 0;
    std::uint64_t total_freq_ = 0;
    std::vector<std::uint8_t> tag_of_word_;
    std::vector<std::string_view> tags_;

    // finalseg HMM（4 状态：B/E/M/S，按 states pool 顺序）
    std::vector<std::string> hmm_states_;
    std::array<double, 4> hmm_start_{};
    double hmm_trans_[4][4] = {};
    std::array<std::vector<std::pair<char32_t, double>>, 4> hmm_emit_;
    int hmm_state_index(char state) const noexcept;

    // posseg（256 combo，id = 按 (state,tag) 排序后的下标）
    std::vector<std::string> pos_states_;
    std::vector<std::string> pos_tags_;
    std::vector<char> combo_state_;
    std::vector<std::string_view> combo_tag_;
    std::vector<double> pos_start_;
    std::vector<std::uint16_t> trans_to_;
    std::vector<double> trans_p_;
    std::vector<std::uint32_t> trans_off_;
    std::vector<std::uint16_t> trans_len_;
    std::vector<double> trans_dense_;  // 256*256, 缺失 = -inf
    std::vector<std::uint32_t> emit_off_;
    std::vector<char32_t> emit_cp_sorted_;
    std::vector<double> emit_p_sorted_;
    std::vector<std::uint32_t> char_cp_;
    std::vector<std::uint32_t> char_off_;
    std::vector<std::uint16_t> char_combo_;
};

}  // namespace gsv::frontend::zh
