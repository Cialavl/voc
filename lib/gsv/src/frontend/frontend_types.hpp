// ============================================================================
// src/frontend/frontend_types.hpp —— 前端公共类型与入口契约（M2）
//
// 依赖方向：frontend -> core；本模块**不得 include torch**。
// 设计依据：docs/frontend_design.md §5.2（公共 API 草案）。
// ============================================================================
#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "frontend/utf8.hpp"

namespace gsv::frontend {

enum class Lang { zh, en, all_zh, yue, all_yue, auto_yue, ja, all_ja, automatic, ko, all_ko };

inline Lang parse_supported_language(std::string_view language) {
    if (language == "en" || language == "all_en") {
        return Lang::en;
    }
    if (language == "all_zh") {
        return Lang::all_zh;
    }
    if (language == "yue") return Lang::yue;
    if (language == "all_yue") return Lang::all_yue;
    if (language == "auto_yue") return Lang::auto_yue;
    if (language == "ja") return Lang::ja;
    if (language == "all_ja") return Lang::all_ja;
    if (language == "ko") return Lang::ko;
    if (language == "all_ko") return Lang::all_ko;
    if (language == "auto") return Lang::automatic;
    return Lang::zh;
}

inline bool is_supported_language(std::string_view language) {
    return language.empty() || language == "zh" || language == "en" ||
           language == "all_zh" || language == "auto" || language == "yue" ||
           language == "all_yue" || language == "auto_yue" || language == "ja" || language == "all_ja" ||
           language == "ko" || language == "all_ko";
}

enum class PolyphoneMode {
    dict,  // pypinyin 词典 + 覆盖表（M2-a 先跑通；与 G2PW 差异 0.59%~1.4%）
    onnx,  // G2PW g2pW.onnx（需要 onnxruntime；M2-b 切换）
};

struct Options {
    std::filesystem::path data_dir;  // models/frontend（manifest.json 所在目录）
    PolyphoneMode poly_mode = PolyphoneMode::dict;
    std::string text_split_method = "cut1";  // 与 TTS.py 默认一致
};

// 一个 LangSegmenter 段；is_zh 表示该段使用中文 BERT。
struct Segment {
    bool is_zh = false;
    std::string raw_text;   // 段原始文本（clean 前）
    std::string norm_text;  // 段规范化文本
    std::vector<int32_t> phones;     // symbols2 id
    std::vector<int32_t> word2ph;    // zh/yue：len == norm_text 码点数，sum == len(phones)
    std::vector<int32_t> input_ids;  // 仅 zh：[CLS] + 每字符 1 token + [SEP]
    std::vector<int32_t> attention_mask;
    std::vector<int32_t> token_type_ids;
};

// preprocess 的一个 chunk（对应 Python TextPreprocessor.preprocess 的一个元素）
struct Chunk {
    std::string raw_text;             // 该 chunk 的原始文本
    std::string norm_text;            // 各段 norm 拼接
    std::vector<int32_t> phones;      // 各段 phones 拼接
    std::vector<Segment> segments;    // pipeline 层对 is_zh 段逐段调用 bert.pt
};

struct Error {
    std::string code;     // 例如 "empty_text" / "empty_norm_segment" / "data_missing"
    std::string message;
    std::string repro;    // 可复现用的输入片段
};

// 前端主入口：与 Python TextPreprocessor 的三层语义一一对应。
//   split_text   == pre_seg_text
//   process      == get_phones_and_bert（单 chunk，含 <6 phones 递归补 "."）
//   preprocess   == preprocess（replace_consecutive_punctuation -> pre_seg_text -> 逐 chunk process）
class Frontend {
public:
    static std::optional<Error> create(Options options, Frontend* out);
    Frontend();  // pimpl：构造/析构都放在 .cpp（Impl 完整类型可见处）
    ~Frontend();  // pimpl：析构必须在 .cpp 里（Impl 完整类型可见处）

    // 加载是否成功
    bool ready() const noexcept { return ready_; }
    const Options& options() const noexcept { return options_; }

    // 对应 pre_seg_text：切句/补标点/长文本拆分
    std::optional<Error> split_text(std::string_view text, Lang lang, std::string_view method,
                                    std::vector<std::string>* out) const;

    // 对应 get_phones_and_bert：一段文本 -> 一个 Chunk（含多个 Segment；
    // chunk.phones/norm_text 是各段拼接，chunk.segments 供 pipeline 逐段调 bert.pt）
    std::optional<Error> process(std::string_view text, Lang lang, Chunk* out) const;
    // 1-get-text applies the manifest language to the entire line.
    std::optional<Error> process_training_text(std::string_view text, Lang lang, Chunk* out) const;

    // 对应 preprocess：完整链路 -> 若干 Chunk
    std::optional<Error> preprocess(std::string_view text, Lang lang, std::string_view method,
                                    std::vector<Chunk>* out) const;

private:
    enum class TextMode { inference, short_retry, training };
    std::optional<Error> process_folded(std::string_view folded, Lang lang, TextMode mode, Chunk* out) const;

    Options options_{};
    bool ready_ = false;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// ---------- 子模块契约（供实现分散到多个 .cpp 时共用；实现见 zh/ en/ lang/ 目录） ----------
// 注意：文本切分入口以 src/frontend/pre_seg.hpp 为准：
//   std::vector<std::string> preseg_split_text(std::string_view text, bool is_en, std::string_view method);
// 这里不再重复声明（曾有一份 (Lang) 签名，与实现冲突）。

// lang/lang_splitter.cpp：把文本切成 [{lang, text}]（zh 目标下只区分 en / 非 en；en 目标不要调用）
struct LangPiece {
    bool is_en = false;
    std::string text;
    Lang detected = Lang::zh;
};

// zh/zh_g2p.cpp：中文段 clean_text
struct ZhCleanResult {
    std::string norm_text;
    std::vector<uint32_t> phones;    // 符号 id（symbols2）
    std::vector<int32_t> word2ph;
};

// en/en_clean_text.cpp：英文段 clean_text
struct EnCleanResult {
    std::string norm_text;
    std::vector<uint32_t> phones;
};

}  // namespace gsv::frontend
