// ============================================================================
// src/frontend/frontend.cpp —— M2 集成层：Frontend::create / split_text / process / preprocess
//
// 严格对应 Python：
//   preprocess        == TextPreprocessor.preprocess        (TextPreprocessor.py:59-75)
//   split_text        == TextPreprocessor.pre_seg_text      (:77-115)
//   process           == TextPreprocessor.get_phones_and_bert(:122-189)
//   clean_text_inf    == cleaner.clean_text                  (每段：规范 -> g2p -> symbols2 id)
//
// 关键语义（与 Python 对齐）：
//   * preprocess 先 replace_consecutive_punctuation，再 pre_seg_text，再逐 chunk process；
//   * process 先 re.sub(r' {2,}', ' ', text) 折叠空格；
//   * language=="en" 时整段当 en（不走 LangSegmenter）；"zh" 走 lang_split 的 en/非en 分段；
//   * zh 段：zh_text_normalize（内置 ￥/^ 首个符号替换为 ','） -> zh_clean_text_g2p ->
//     若原始段文本命中 ￥/^，把 phones 里所有 ','(id 1) 换成 SP2(78)/SP3(79)；
//   * 非 zh 段：en_clean_text（内含 len<4 补 ',' 与 UNK）；
//   * len(phones)<6 且非 final 时，用 "." + text 递归一次（final=true）；
//   * zh 段额外构造 BERT 4 元组中的 ids/mask/type_ids（en 段留空，pipeline 填零）。
// ============================================================================
#include "frontend/frontend.hpp"

#include <utility>

#include "frontend/bert_input.hpp"
#include "frontend/data/gsvf.hpp"
#include "frontend/en/en_clean_text.hpp"
#include "frontend/ja/japanese.hpp"
#include "frontend/ko/korean.hpp"
#include "frontend/lang/lang_splitter.hpp"
#include "frontend/pre_seg.hpp"
#include "frontend/yue/cantonese.hpp"
#include "frontend/zh/zh_g2p.hpp"
#include "frontend/zh/zh_normalize.hpp"
#include "symbols.hpp"  // out/models/frontend/symbols.hpp（kSymbolId_*）

namespace gsv::frontend {
namespace {

// Python: re.sub(r' {2,}', ' ', text) —— 仅 ASCII 空格
std::string fold_spaces(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    bool prev_space = false;
    for (const char ch : text) {
        if (ch == ' ') {
            if (prev_space) {
                continue;
            }
            prev_space = true;
        } else {
            prev_space = false;
        }
        out.push_back(ch);
    }
    return out;
}

bool has_cp(std::string_view text, char32_t cp) { return gsv::utf8::contains(text, cp); }

// cleaner.clean_text 的 special 表顺序：("￥", zh, SP2), ("^", zh, SP3)
int special_target(std::string_view raw_zh_segment) {
    // Python special 表：("￥", "zh", "SP2") 在前，("^", "zh", "SP3") 在后；
    // 命中第一个就把该符号替换为 ',' 后重启 clean_text，所以只可能有一种目标符号。
    if (has_cp(raw_zh_segment, 0xFFE5U)) {  // ￥ FULLWIDTH YEN SIGN
        return generated::kSymbolId_SP2;
    }
    if (has_cp(raw_zh_segment, 0x005EU)) {  // ^
        return generated::kSymbolId_SP3;
    }
    return 0;
}

std::vector<std::int32_t> to_i32(const std::vector<std::uint32_t>& src) {
    std::vector<std::int32_t> out(src.begin(), src.end());
    return out;
}

Error make_error(std::string code, std::string message, std::string repro = {}) {
    return Error{std::move(code), std::move(message), std::move(repro)};
}

}  // namespace

struct Frontend::Impl {
    std::unique_ptr<data::FrontendData> data;
};

Frontend::Frontend() = default;
Frontend::~Frontend() = default;

std::optional<Error> Frontend::create(Options options, Frontend* out) {
    if (out == nullptr) {
        return make_error("frontend_invalid", "out is null");
    }
    auto impl = std::make_unique<Impl>();
    impl->data = std::make_unique<data::FrontendData>();
    if (auto err = data::FrontendData::open(options.data_dir, impl->data.get())) {
        return err;
    }
    out->options_ = std::move(options);
    out->impl_ = std::move(impl);
    out->ready_ = true;
    return std::nullopt;
}

std::optional<Error> Frontend::split_text(std::string_view text, Lang lang, std::string_view method,
                                          std::vector<std::string>* out) const {
    if (!ready_ || out == nullptr) {
        return make_error("frontend_not_ready", "Frontend::create() not called");
    }
    try {
        *out = preseg_split_text(text, lang == Lang::en, method);
    } catch (const std::invalid_argument& e) {
        return make_error("text_split_method", e.what(), std::string(text));
    } catch (const std::runtime_error& e) {
        return make_error("empty_text", e.what(), std::string(text));
    }
    return std::nullopt;
}

std::optional<Error> Frontend::process(std::string_view text, Lang lang, Chunk* out) const {
    if (!ready_ || out == nullptr) {
        return make_error("frontend_not_ready", "Frontend::create() not called");
    }
    const std::string folded = fold_spaces(text);
    return process_folded(folded, lang, TextMode::inference, out);
}

std::optional<Error> Frontend::process_training_text(std::string_view text, Lang lang, Chunk* out) const {
    if (!ready_ || !out) return make_error("frontend_not_ready", "Frontend::create() not called");
    return process_folded(text, lang, TextMode::training, out);
}

std::optional<Error> Frontend::process_folded(std::string_view folded, Lang lang, TextMode mode,
                                              Chunk* out) const {
    Chunk chunk;
    chunk.raw_text = std::string(folded);
    const bool automatic = lang == Lang::automatic || lang == Lang::auto_yue;

    std::vector<LangPiece> pieces;
    if (lang == Lang::en || mode == TextMode::training) {
        pieces.push_back(LangPiece{lang == Lang::en, std::string(folded)});
    } else {
        auto split_mode = LangSplitMode::merge_non_english;
        if (lang == Lang::all_zh || lang == Lang::all_yue) split_mode = LangSplitMode::force_chinese;
        if (lang == Lang::all_ja) split_mode = LangSplitMode::force_japanese;
        if (lang == Lang::all_ko) split_mode = LangSplitMode::force_korean;
        if (automatic) split_mode = LangSplitMode::detect;
        if (auto err = lang_split(folded, *impl_->data, &pieces, split_mode)) {
            return err;
        }
    }

    for (const LangPiece& piece : pieces) {
        Segment seg;
        seg.raw_text = piece.text;
        const bool japanese = lang == Lang::ja || lang == Lang::all_ja || (automatic && piece.detected == Lang::ja);
        const bool korean = lang == Lang::ko || lang == Lang::all_ko || (automatic && piece.detected == Lang::ko);
        const bool cantonese = lang == Lang::yue || lang == Lang::all_yue ||
                               (lang == Lang::auto_yue && piece.detected == Lang::zh);
        seg.is_zh = !piece.is_en && !japanese && !korean && !cantonese;
        if (piece.is_en) {
            EnCleanResult res;
            if (auto err = en::en_clean_text(piece.text, *impl_->data, &res)) {
                return err;
            }
            seg.norm_text = std::move(res.norm_text);
            seg.phones = to_i32(res.phones);
            // en 段无 word2ph / 无 BERT 输入（pipeline 用全零 [1024,T]）
        } else if (japanese || korean) {
            EnCleanResult res;
            const auto g2p = japanese ? japanese_g2p : korean_g2p;
            if (auto err = g2p(piece.text, impl_->data->dir(), &res)) return err;
            seg.norm_text = std::move(res.norm_text);
            seg.phones = to_i32(res.phones);
        } else if (cantonese) {
            std::string norm;
            if (auto err = yue_text_normalize(piece.text, *impl_->data, &norm)) return err;
            ZhCleanResult res;
            if (auto err = cantonese_g2p(norm, &res)) return err;
            seg.norm_text = std::move(res.norm_text);
            seg.phones = to_i32(res.phones);
            seg.word2ph = std::move(res.word2ph);
        } else {
            std::string norm;
            if (auto err = zh_text_normalize(piece.text, *impl_->data, &norm)) {
                return err;
            }
            ZhCleanResult res;
            if (auto err = zh_clean_text_g2p(norm, *impl_->data, &res)) {
                return err;
            }
            seg.norm_text = std::move(res.norm_text);
            seg.phones = to_i32(res.phones);
            seg.word2ph = std::move(res.word2ph);
            // clean_text 的 clean_special：命中 ￥/^ 时，phones 里所有 ',' 换成 SP2/SP3
            const int target = special_target(piece.text);
            if (target != 0) {
                for (auto& id : seg.phones) {
                    if (id == generated::kSymbolId_comma) {
                        id = target;
                    }
                }
            }
            if (auto err = bert_encode_chars(seg.norm_text, *impl_->data, &seg.input_ids, &seg.attention_mask,
                                             &seg.token_type_ids)) {
                return err;
            }
        }
        chunk.norm_text += seg.norm_text;
        chunk.phones.insert(chunk.phones.end(), seg.phones.begin(), seg.phones.end());
        chunk.segments.push_back(std::move(seg));
    }

    // get_phones_and_bert: if not final and len(phones) < 6 -> 用 "." + text 递归一次
    if (mode == TextMode::inference && chunk.phones.size() < 6) {
        std::string retried = ".";
        retried += folded;
        return process_folded(retried, lang, TextMode::short_retry, out);
    }

    *out = std::move(chunk);
    return std::nullopt;
}

std::optional<Error> Frontend::preprocess(std::string_view text, Lang lang, std::string_view method,
                                          std::vector<Chunk>* out) const {
    if (!ready_ || out == nullptr) {
        return make_error("frontend_not_ready", "Frontend::create() not called");
    }
    out->clear();
    const std::string deduped = replace_consecutive_punctuation(text);
    std::vector<std::string> texts;
    if (auto err = split_text(deduped, lang, method, &texts)) {
        return err;
    }
    for (const std::string& piece : texts) {
        Chunk chunk;
        if (auto err = process(piece, lang, &chunk)) {
            return err;
        }
        if (chunk.norm_text.empty()) {  // Python: if phones is None or norm_text == "": continue
            continue;
        }
        out->push_back(std::move(chunk));
    }
    return std::nullopt;
}

}  // namespace gsv::frontend
