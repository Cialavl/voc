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
#pragma once

#include <optional>
#include <string_view>

#include "frontend/frontend_types.hpp"

namespace gsv::frontend::data {
class FrontendData;
}  // namespace gsv::frontend::data

namespace gsv::frontend::en {

// en 段 clean_text：返回 norm_text 与 symbols2 id 序列。
std::optional<Error> en_clean_text(std::string_view text, const data::FrontendData& data, EnCleanResult* out);

}  // namespace gsv::frontend::en
