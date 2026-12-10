// ============================================================================
// src/frontend/bert_input.hpp —— BERT 字符级输入构造（zh 段 norm_text -> ids/mask/type_ids）
//
// 依据：GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large/tokenizer.json
//   normalizer=BertNormalizer(clean_text, handle_chinese_chars, lowercase, strip_accents=True)
//   pre_tokenizer=BertPreTokenizer, model=WordPiece, post=TemplateProcessing([CLS] A [SEP])
// 结论（docs/frontend_design.md §1.4）：zh 的 norm_text 只含 [\u4e00-\u9fa5!?…,.-]（外加 SP/UNK 等
// symbols 不会进 norm），每字符恰好 1 token（… -> [UNK] 也是 1 个），所以不需要通用 WordPiece 引擎，
// 只需「字符 -> vocab id / UNK」映射表（out/models/frontend/bert_chars.bin，由 m2-data 导出）：
//   cjk_ids[cp - 0x4E00]（0x4E00..0x9FA5）
//   punct_cp/punct_ids（! ? … , . -，其中 … -> UNK 100）
//   extra_cp/extra_ids（vocab 中 token 与字面相同的单字符，如字母/数字/其它标点）
//   fold_cp/fold_ids（lowercase 折叠后 token 与字面不同的单字符，如大写字母）
//   ascii_ids[cp-0x20]（0x20..0x7E 兜底表）
//   以上都未命中 -> UNK(100)
//
// 输出：input_ids = [CLS] + 每字符 1 id + [SEP]；attention_mask 全 1；token_type_ids 全 0；
//       不变量 len(input_ids) == len(norm_text) + 2（Python 的 word2ph 断言依赖它）。
// 注：函数不修改文本；调用方应传入 zh clean_text 的 norm_text（已做规范化/过滤）。
// ============================================================================
#pragma once

#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

#include "frontend/data/gsvf.hpp"
#include "frontend/frontend_types.hpp"

namespace gsv::frontend {

// zh norm_text -> BERT 4 元组中的 3 个 id 序列（word2ph 由 zh_g2p 提供）。
// 失败仅可能来自 bert_chars.bin 缺失/格式错误（Error{code="frontend_data"}）。
std::optional<Error> bert_encode_chars(std::string_view norm_text, const data::FrontendData& data,
                                       std::vector<std::int32_t>* input_ids,
                                       std::vector<std::int32_t>* attention_mask,
                                       std::vector<std::int32_t>* token_type_ids);

}  // namespace gsv::frontend
