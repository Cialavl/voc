// ============================================================================
// src/frontend/zh/g2pw_onnx.hpp —— G2PW 多音字 ONNX 推理（onnxruntime 动态加载）
//
// 设计：
//   * 不链接 onnxruntime.lib，也不在 exe 启动时依赖 onnxruntime.dll：
//     首次构造时 LoadLibrary("onnxruntime.dll")（可用 GSV_ORT_DLL 指定路径），
//     取 OrtGetApiBase()->GetApi(ORT_API_VERSION)，之后全程走 C API 函数指针。
//   * 需要的模型侧数据全部来自已导出的前端数据：
//       g2pw/chars.bin（chars / labels / mask_bits / meta）
//       g2pw/bopomofo2pinyin.bin
//       bert_chars.bin（tokenizer char->id / [CLS] [SEP] / [UNK]）
//       g2pw/g2pW.onnx（ONNX 模型）
//   * 输入构造对齐 GPT_SoVITS/text/g2pw/dataset.py::prepare_onnx_input
//     （纯中文窗口：tokens = 逐字；position_id = query 在窗口中的下标 + 1）：
//       input_ids[1,N] int64 = [CLS] + ids + [SEP]（按 batch 内最长 padding）
//       token_type_ids / attention_mask[1,N] int64
//       phoneme_mask[B,1305] float（chars.bin mask_bits 行）
//       char_ids[B] int64（chars.bin 中字符下标）
//       position_ids[B] int64
//   * 输出 probs[B,1305]；argmax 后 labels[pred]（注音）-> 无声调表转拼音 + 声调。
// ============================================================================
#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "frontend/frontend_types.hpp"

namespace gsv::frontend::zh {

class G2PWOnnx {
public:
    G2PWOnnx();
    ~G2PWOnnx();
    G2PWOnnx(G2PWOnnx&&) noexcept;
    G2PWOnnx& operator=(G2PWOnnx&&) noexcept;
    G2PWOnnx(const G2PWOnnx&) = delete;
    G2PWOnnx& operator=(const G2PWOnnx&) = delete;

    // data_dir = out/models/frontend。失败（数据缺失 / ORT 不可用 / 模型加载失败）返回 Error，
    // 调用方据此回退到词典模式；不抛异常。
    static std::optional<Error> load(const std::filesystem::path& data_dir,
                                     std::unique_ptr<G2PWOnnx>* out);

    bool ready() const noexcept;

    // window_text：纯中文窗口文本（码点）；query_positions：每个查询字在 window_text 中的码点下标。
    // 返回与 query_positions 等长的 TONE3 拼音（失败/不支持的字符返回空串，调用方保留原 pypinyin 结果）。
    std::optional<Error> predict(std::string_view window_text,
                                 const std::vector<std::int32_t>& query_positions,
                                 std::vector<std::string>* out) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace gsv::frontend::zh
