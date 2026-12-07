// ============================================================================
// src/frontend/zh/zh_g2p.hpp —— 中文段 g2p（norm_text -> phones / word2ph）
//
// 公共入口（本模块唯一对外契约）：
//     std::optional<Error> zh_clean_text_g2p(std::string_view norm_text,
//                                            const data::FrontendData& data,
//                                            ZhCleanResult* out);
// 输入是 chinese2.text_normalize 之后的 norm_text（￥/^ 的 clean_special 逗号替换
// 属于 cleaner.clean_text 层，不在本函数内）。输出 phones = symbols2 id、word2ph，
// 且与 Python 一致满足 len(word2ph)==len(norm_text 码点) 且 sum(word2ph)==len(phones)。
//
// 实现要点（顺序严格照 chinese2._g2p）：
//   g2p 按标点切句 -> 去 ASCII 字母 -> G2PW(dict 模式) 逐字拼音 -> posseg.lcut
//   -> pre_merge_for_modify -> correct_pronunciation -> to_initials/to_finals_tone3
//   -> modified_tone -> _merge_erhua -> opencpop 映射 + v_rep_map/pinyin_rep_map -> symbols2。
// ============================================================================
#pragma once

#include <optional>
#include <string_view>

#include "frontend/data/gsvf.hpp"
#include "frontend/frontend_types.hpp"

namespace gsv::frontend {

std::optional<Error> zh_clean_text_g2p(std::string_view norm_text, const data::FrontendData& data,
                                       ZhCleanResult* out);

}  // namespace gsv::frontend
