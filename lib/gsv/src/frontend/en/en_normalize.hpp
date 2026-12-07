// ============================================================================
// src/frontend/en/en_normalize.hpp —— 英文 text_normalize（english.py + expend.py）
//
// 严格复刻：
//   GPT_SoVITS/text/english.py:233-245   text_normalize（rep_map -> normalize -> 连续标点折叠）
//   GPT_SoVITS/text/en_normalization/expend.py:281-317  normalize（顺序与规则逐条照抄）
// 注意：english.py 的 rep_map 用 re.escape 把 [;:：，；] / ["’] 当成"字面串"，
//       因此实际只替换 「 ; : ， ； (等字面串) / ["’](字面串) / 。/！/？ 」——见下方实现注释。
// ============================================================================
#pragma once

#include <optional>
#include <string>
#include <string_view>

#include "frontend/frontend_types.hpp"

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
