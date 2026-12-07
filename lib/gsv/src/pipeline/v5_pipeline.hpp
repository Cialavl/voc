// ============================================================================
// gsv_cpp —— src/pipeline/v5_pipeline.hpp
//
// v5 推理主管线：把 TorchScript 模块按「逐段加载 -> 前向 -> 释放」串起来，
// 严格控制内存峰值（单个 SoVITS 相关模块就有 1.4 GB，不能同时驻留 6 个）。
//
// 数据流（严格对齐 GPT_SoVITS/TTS_infer_pack/TTS.py::using_vocoder_synthesis 与
// module/models_v5.py::synthesize_v5_mel）：
//   ref16k --(+9600 zeros, TTS.py:908 quirk)--> ssl --> vq --> codes(25Hz)
//   ref32k --> refprep --> ge, mel2
//   codes + phones0 + ge --> encp --> fea_ref
//   codes + phones0/1 + bert0/1 + top_k --(seed)--> t2s --> pred_semantic
//   pred_semantic + phones1 + ge --> encp --> fea_todo
//   (fea_ref, fea_todo, mel2) --(分块 + 滚动尾)--> cfm x N 块 --> final_mel_norm
//   final_mel_norm --(denorm)--> final_mel_denorm --vocoder--> wav[1,1,N]
// ============================================================================
#pragma once

#include "pipeline/chunk_plan.hpp"
#include "gsv/cache_dit.h"

#include <torch/torch.h>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <vector>

namespace gsv::pipeline {

struct PipelineInputs {
    torch::Tensor ref16k;   // [1,N16] fp32  16 kHz 参考波形
    torch::Tensor ref32k;   // [1,N32] fp32  32 kHz 参考波形
    torch::Tensor phones0;  // [1,T0] int64  参考文本音素
    torch::Tensor phones1;  // [1,T1] int64  待合成文本音素
    torch::Tensor bert0;    // [T0,1024] fp32
    torch::Tensor bert1;    // [T1,1024] fp32
    torch::Tensor top_k;    // [1] int64     T2S 采样 top_k（v5 官方 15）
    // T2S 采样参数（WebUI/API 默认 1.0 / 1.0 / 1.35；与 top_k 一起进 t2s.pt 的标量入参）
    double top_p = 1.0;
    double temperature = 1.0;
    double repetition_penalty = 1.35;
    // 目标文本的语速（1.0 = 原速；与 Python decode_encp 的 speed 完全同义，仅作用于 fea_todo）
    double speed = 1.0;
    std::int64_t seed = 20261121;  // t2s 采样种子（cfm 的 x0 噪声继续沿用该 RNG 流）
    // CFM 采样参数。没有匹配的导出变体时使用原生运行时采样器。
    //   sample_steps == 0 → 用模型目录 meta.json 的默认变体（v5turbo=4 步 / v5dev=32 步）
    //   cfg_rate 为 NaN  → 用默认（v5turbo=0 / v5dev=1.3）
    // 任一字段单独省略时，用模型默认值补齐。
    std::int64_t sample_steps = 0;
    double cfg_rate = std::numeric_limits<double>::quiet_NaN();
    CacheDitOptions cache_dit;
    bool use_flash_attention = true;
    bool use_cuda_graph = false;
};

// 单块中间量（对拍用）
struct ChunkRecord {
    std::int64_t index = 0;
    std::int64_t target_start = 0;
    std::int64_t target_end = 0;
    torch::Tensor mu;         // [1, mu_frames, 512]
    torch::Tensor x_lens;     // [1] int64
    torch::Tensor prompt;     // [1,100,prompt_frames]
    torch::Tensor x0;         // [1,100,mu_frames]
    torch::Tensor mel_full;   // [1,100,mu_frames]（含 prompt 区，归一化域）
    torch::Tensor generated;  // [1,100,target_frames]（裁掉 prompt 区）
};

struct PipelineOutput {
    torch::Tensor ssl;                // [1,768,T50]
    torch::Tensor codes;              // [T25] int64（1-D，与 vq.pt 输出一致）
    torch::Tensor ge;                 // [1,512,1]
    torch::Tensor mel2;               // [1,100,T100]（归一化域）
    torch::Tensor fea_ref;            // [1,512,T100]
    torch::Tensor pred_semantic;      // [1,1,T'] int64
    torch::Tensor fea_todo;           // [1,512,T100]
    torch::Tensor final_mel_norm;     // [1,100,T]
    torch::Tensor final_mel_denorm;   // [1,100,T]
    torch::Tensor wav;                // [1,1,N]（48 kHz）
    ChunkPlan plan;
    std::vector<ChunkRecord> chunks;
};

// x0 提供者：index=块序号，frames=mu 帧数，返回 [1,100,frames] fp32。
// 留空表示用 torch::randn（与 Python 参考实现同 RNG 顺序）；探针链路可注入固定噪声。
using X0Provider = std::function<torch::Tensor(std::int64_t index, std::int64_t frames)>;

struct PipelineOptions {
    V5ChunkConfig chunk{};
    // TTS.py:908 的历史遗留：零填充长度用 configs.sampling_rate(=32000)*0.3 = 9600，
    // 却拼接到 16 kHz 波形后面（等价 0.6 s @16k）。为保证与 Python 逐样本一致，原样复刻。
    std::int64_t ssl_silence_samples = 9600;
    bool keep_chunks = true;
    // true（默认）= 进入管线时 set_seed(seed)，与单 chunk 对拍约定一致；
    // false = 不重置 RNG（多 chunk 连续推理时由调用方在开始处只种一次，和 Python TTS.run 一致）。
    bool reseed = true;
    // Archived probes were generated with the complete export's terminal-token convention.
    bool use_exported_t2s = false;
    X0Provider x0_provider;
    // 流式回调：每生成一个 CFM 块就调用（块内 mel -> denorm -> vocoder -> 48k wav[1,1,N]）。
    // 设置后不再对整段 mel 跑一次 vocoder，PipelineOutput::wav 为空（其余中间量照常填充）。
    std::function<void(std::int64_t chunk_index, const torch::Tensor& wav)> chunk_wav_callback;
};

// 跑完整 v5 管线。models_dir 下需要 8 个 .pt。异常用 std::runtime_error 抛出。
PipelineOutput run_v5_pipeline(const std::filesystem::path& models_dir, const PipelineInputs& inputs,
                               const PipelineOptions& options = {});

}  // namespace gsv::pipeline
