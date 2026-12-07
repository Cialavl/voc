// ============================================================================
// src/pipeline/infer.hpp —— --infer：文本 + 参考音 -> 48 kHz wav（功能对齐 WebUI 推理）
//
// 数据流（对齐 GPT_SoVITS/inference_webui.py::get_tts_wav / TTS.run 的非流式路径）：
//   ref_text  --Frontend.process-->  phones0 / bert0（zh 段过 bert.pt，en 段补零）
//   text      --Frontend.preprocess(cutX)--> 若干 chunk（每 chunk: phones1/bert1）
//   ref_wav   --(resample 16k/32k)-->  ref16k / ref32k
//   每个 chunk: run_v5_pipeline -> 48k 片段；片段峰值>1 归一化；末尾补
//               int(32000 * fragment_interval) 个零（复刻 TTS.py audio_postprocess）
//   片段拼接 -> out wav（48 kHz / mono / PCM16）
//
// 支持的推理参数：
//   * top_k / top_p / temperature / repetition_penalty / speed / seed / fragment_interval 均可调；
//   * sample_steps / cfg_rate 支持原生运行时采样，也可使用匹配的导出变体；
//   * V5 Turbo 和 V5 Dev 支持流式、cache-dit 和批量 T2S。
// ============================================================================
#pragma once

#include "gsv/cache_dit.h"

#include "frontend/frontend_types.hpp"

#include <cstdint>
#include <filesystem>
#include <limits>
#include <string>

namespace gsv::pipeline {

struct InferOptions {
    std::filesystem::path gpt_weights;
    std::filesystem::path sovits_weights;
    std::filesystem::path sovits_base;
    std::filesystem::path models_dir;   // 8 个 .pt
    std::filesystem::path data_dir;     // out/models/frontend
    std::filesystem::path ref_wav;      // 参考音频
    std::filesystem::path ref16k_wav;   // 可选：直接给 16k（隔离重采样差异，A/B 用）
    std::filesystem::path ref32k_wav;   // 可选：直接给 32k
    std::string ref_text;               // 参考文本（与 ref_wav 内容一致）
    std::string text;                   // 待合成文本
    frontend::Lang ref_lang = frontend::Lang::zh;
    frontend::Lang text_lang = frontend::Lang::zh;
    std::string split_method = "cut1";
    std::int64_t top_k = 15;
    double top_p = 1.0;
    double temperature = 1.0;
    double repetition_penalty = 1.35;
    double speed = 1.0;
    std::int64_t seed = 42;
    double fragment_interval = 0.3;
    // CFM 运行时变体（导出期常量，只能选已导出变体）：0 = 模型默认 steps，NaN = 模型默认 cfg
    std::int64_t sample_steps = 0;
    double cfg_rate = std::numeric_limits<double>::quiet_NaN();
    CacheDitOptions cache_dit;
    std::filesystem::path out_wav;
    std::filesystem::path stream_dir;  // 非空 = 流式模式（逐 CFM 块）：每块立刻写 chunk_XXX.wav，不写整段 wav
    // 分段返回（官方 TTS.run(return_fragment=True) 语义）：按文本 chunk 逐段返回并写
    // <out>_fragments/fragment_XXX.wav（每段 = 峰值归一化后的该段音频 + int(32000*interval) 静音）；
    // 同时仍写拼接后的整段 out_wav。与 stream_dir 互斥（后者是逐 CFM 块）。
    bool return_fragment = false;
    // ---- 批量 T2S（阶段 1，官方 TTS.run batch/parallel_infer 语义；见 docs/batch_infer_design.md）----
    // batch_size<=1 = 原逐条路径（零行为变化）；>1 = 文本 chunk 按官方 to_batch 分组，
    // 每组一次 t2s_batch.pt 批采样，VITS/CFM 仍逐 chunk 串行（官方 v5 同架构）。
    int batch_size = 1;
    double batch_threshold = 0.75;  // 官方 batch_threshold（split_bucket 贪心切批用）
    bool split_bucket = true;       // 官方 split_bucket（v5 官方在并行时也会关闭，见 infer.cpp 日志）
    bool use_cuda = false;             // GPU 版 exe（gsv_infer_gpu.exe）用；CPU-only 构建会报错
    int device_index = 0;
    // fp16 三态：-1 = auto（官方 device_config 规则）、1 = on、0 = off。
    // 仅 --infer 使用；CPU 设备/CPU-only 构建自动回退 fp32（写 warn）。
    int fp16_mode = -1;
    int repeat = 1;                    // 同一会话重复合成次数（测常驻会话/GPU 预热后性能）
};

// 退出码：0 成功 / 2 参数或数据错误 / 1 运行时异常（由 main 捕获再映射）
int run_infer(const InferOptions& options);

}  // namespace gsv::pipeline
