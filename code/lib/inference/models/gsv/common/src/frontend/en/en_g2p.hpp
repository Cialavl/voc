// ============================================================================
// src/frontend/en/en_g2p.hpp —— GPT-SoVITS english.g2p（en_G2p 覆盖版）
//
// 严格复刻 GPT_SoVITS/text/english.py:248-368（en_G2p.__call__/qryword、g2p 过滤与
// replace_phs）以及 g2p_en 2.1.0 的 5 级回退：
//   cmudict -> namedict(仅 istitle) -> 长度<=3 逐字母 -> 's 所有格 -> wordsegment ->
//   neural predict
// 输出仍是"symbols2 里的符号字符串"，由 cleaner 的规则映射成 id。
// ============================================================================
#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "frontend/frontend_types.hpp"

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
