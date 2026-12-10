// ============================================================================
// src/frontend/zh/polyphone_dict.hpp —— G2PW 词典模式（不跑 ONNX）
//
// 数据（README §3.5）：
//   g2pw/chars.bin           polyphonic_chars_new = chars - non_poly（3563 字）
//   g2pw/monophonic.bin      9473 单音字 -> 注音（带调）
//   g2pw/bopomofo2pinyin.bin 424 条无声调注音 -> 拼音
//   g2pw/char_bopomofo.bin   41497 字（仅用于“走 pypinyin 分支”的判定，取值同 else）
//   g2pw/polyphonic_words.bin correct_pronunciation 45,047 词覆盖表
//
// dict 模式 = 把 G2PWOnnxConverter.__call__/_prepare_data 的 ONNX 分支替换为 pypinyin 兜底：
//   * 逐字来源三分支与 Python 完全同构（按 OpenCC s2tw 后的字形判定，见 s2tw_char_map.hpp）；
//   * poly 字 -> pypinyin 句级 TONE3 结果；
//     mono 字 -> monophonic 表（注音转拼音，与 Python style_convert_func 一致）；
//     其余     -> pypinyin 句级 TONE3 结果。
//   * 不加载 g2pW.onnx（M2-b 再切 ONNX；接口保持不变）。
// ============================================================================
#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "frontend/data/gsvf.hpp"
#include "frontend/frontend_types.hpp"
#include "frontend/zh/pypinyin.hpp"
#include "frontend/zh/zh_internal.hpp"

namespace gsv::frontend::zh {

class G2PWOnnx;  // g2pw_onnx.hpp

class PolyphoneDict {
public:
    PolyphoneDict();
    ~PolyphoneDict();
    PolyphoneDict(PolyphoneDict&&) noexcept;
    PolyphoneDict& operator=(PolyphoneDict&&) noexcept;
    PolyphoneDict(const PolyphoneDict&) = delete;
    PolyphoneDict& operator=(const PolyphoneDict&) = delete;

    static std::optional<Error> load(const std::filesystem::path& data_dir, PolyphoneDict* out);

    // 对应 G2PWOnnxConverter.__call__ 的 dict 模式：每句返回逐字 TONE3 拼音（长度 == 句子码点数）。
    std::optional<Error> predict(const std::vector<std::string_view>& sentences, const Pypinyin& pypinyin,
                                 std::vector<std::vector<std::string>>* out) const;

    // chinese2.correct_pronunciation(word, word_pinyins)
    std::optional<Error> correct_pronunciation(std::string_view word,
                                               std::vector<std::string>* pinyins) const;

    // checker / 调试
    bool is_polyphonic_char(char32_t cp) const;
    bool monophonic_pinyin(char32_t cp, std::string* pinyin) const;
    bool is_char_bopomofo(char32_t cp) const;
    std::size_t polyphonic_word_count() const noexcept { return word_count_; }

    bool ready() const noexcept { return ready_; }
    // ONNX 多音字模型是否可用（不可用时自动退回词典模式）
    bool onnx_ready() const noexcept { return onnx_ != nullptr; }

private:
    static int find_cp(const std::vector<std::uint32_t>& sorted, char32_t cp);
    bool lookup_word_pinyins(std::string_view word, std::vector<std::string>* out) const;

    data::GsvfFile chars_file_;
    data::GsvfFile mono_file_;
    data::GsvfFile bopomofo_file_;
    data::GsvfFile words_file_;
    data::GsvfFile char_bopomofo_file_;
    bool ready_ = false;

    std::vector<std::uint32_t> poly_cps_;        // chars - non_poly，升序
    std::vector<std::uint32_t> mono_cps_;        // 升序
    std::vector<std::string> mono_pinyin_;       // 与 mono_cps_ 平行
    std::vector<std::uint32_t> char_bopomofo_cps_;  // 升序
    std::unordered_map<std::string, std::string_view> bopomofo2pinyin_;

    // polyphonic_words.bin
    std::vector<std::string_view> word_pool_;
    std::span<const std::uint32_t> word_cp_off_;
    std::span<const std::uint32_t> word_cps_;
    std::span<const std::uint32_t> word_off_;
    std::span<const std::uint32_t> word_ids_;
    std::vector<std::string_view> prons_;
    std::vector<std::uint32_t> single_cp_;
    std::vector<std::uint32_t> single_pron_;
    std::size_t word_count_ = 0;
    std::unique_ptr<G2PWOnnx> onnx_;  // 可选：G2PW ONNX（onnxruntime 动态加载）
};

}  // namespace gsv::frontend::zh
