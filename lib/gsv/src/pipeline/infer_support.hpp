// ============================================================================
// src/pipeline/infer_support.hpp —— infer / Engine API 共用的文本特征与音频读取
// ============================================================================
#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "frontend/frontend.hpp"
#include "model/script_module.hpp"
#include "model/encoder_source.hpp"

namespace gsv::pipeline {

// 一个 frontend chunk 转成 T2S 需要的 phones/bert
struct TextFeature {
    torch::Tensor phones;  // [1,T] int64
    torch::Tensor bert;    // [T,1024] fp32（t2s.pt 的输入约定，脚本内部自己 .T）
    std::int64_t tokens = 0;
};

TextFeature build_text_feature(const frontend::Chunk& chunk, gsv::model::ScriptModule& bert,
                               const model::EncoderVocabulary* vocab = nullptr);

// ---- BERT 加载（device-safe 变体优先；CUDA + fp16 时尝试 half）----
struct BertLoadOptions {
    std::filesystem::path cpu_path;   // bert.pt（必需）
    std::filesystem::path gpu_path;   // bert_gpu.pt（可选，device/dtype 动态）
    bool use_cuda = false;
    bool try_half = false;            // fp16 会话：先尝试 half，失败回退 fp32
    int device_index = 0;
    std::filesystem::path weights_source;
};

struct BertLoadResult {
    gsv::model::ScriptModule module;
    bool on_gpu = false;
    bool half = false;
    std::string note;                 // 日志用（CPU / CUDA-fp32 / CUDA-fp16）
};

BertLoadResult load_bert_module(const BertLoadOptions& options);

// 官方 TTS.py:1298-1302 的参考文本前置处理：
//   prompt_text = prompt_text.strip("\n")
//   if prompt_text[-1] not in splits: prompt_text += "。" if prompt_lang != "en" else "."
// splits 来自 GPT_SoVITS/TTS_infer_pack/text_segmentation_method.py:27-41
// （，。？！,.?!~:：—…）。CLI --infer 与 Engine::prepare_reference 共用本函数。
std::string normalize_prompt_text(std::string prompt_text, frontend::Lang prompt_lang);

// 读取 wav 为 [1,N] fp32 单声道，返回原采样率
torch::Tensor load_wav_1n(const std::filesystem::path& path, std::int64_t* sample_rate, const char* what);

// 读取 UTF-8 文本文件（去 BOM）
std::string read_text_file(const std::filesystem::path& path);

}  // namespace gsv::pipeline
