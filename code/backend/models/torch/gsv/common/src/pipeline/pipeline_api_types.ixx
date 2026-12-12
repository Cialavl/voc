module;
#include <c10/core/Stream.h>
#include <torch/types.h>
#include <ATen/core/Tensor.h>

export module gsv.pipeline.api;
import std;
export import gsv;
export import gsv.core;
export import gsv.frontend.frontend;
export import gsv.model;
export import gsv.model.api;
export import gsv.pipeline;
export import rvc.core.api;
export import gsv.acoustic;
export import gsv.reference_audio;
export import gsv.t2s;
export import gsv.text_features;

extern "C++" { namespace torch::jit { struct Module; } }

export extern "C++" {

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

// ============================================================================
// src/pipeline/v5_session.hpp —— v5 常驻推理会话（M3 性能：模块只加载一次）
//
// run_v5_pipeline 每次调用都重新加载 7 个模块（ssl/cfm 等合计 ~3.5GB），对 GUI / 多请求
// 场景太慢。V5Session 把模块常驻内存，并把「参考音预处理」单独抽出来（可缓存复用：
// 同一参考音 + 参考文本的 ssl/codes/ge/mel2/fea_ref 只算一次）。
//
// 内存：全部模块常驻约 2.2GB（不含 bert，bert 由调用方按需加载），31GB 机器无压力。
// ============================================================================

namespace gsv { struct SemanticStreamingOptions; }

namespace gsv::pipeline {

// CUDA sessions use portable reference and semantic graphs when supplied by the model bundle.
enum class ComputeDevice { Cpu, Cuda };

struct V5SessionOptions {
    std::filesystem::path models_dir;
    ComputeDevice device = ComputeDevice::Cpu;
    int device_index = 0;
    // CUDA 版图（cfm_cuda.pt）缺失时是否允许回退到 CPU cfm（会慢 10 倍，但能跑）
    bool allow_cpu_cfm_fallback = true;
    // fp16（调用方已按官方 device_config 规则解析；CPU 会话恒 false）。
    // 实际只对「CUDA 上且图内 dtype 常量安全」的模块生效：ssl/vq/encp_bridge/encp_s2/vocoder；
    // encp_s1/cfm_cuda/refprep/t2s 保持 fp32（探测到图内 fp32 常量，half 前向会 dtype 不匹配）。
    bool fp16 = false;
    // 允许对不支持的模块自动回退 fp32（当前策略是白名单，不会尝试不支持的图；保留该开关供未来）
    bool allow_fp16_fallback = true;
    std::filesystem::path gpt_models_dir;
    std::filesystem::path hubert_source;
    std::filesystem::path sovits_checkpoint;
    std::filesystem::path sovits_base;
};

struct ReferenceCache : ReferenceAudioFeatures {
    torch::Tensor fea_ref;  // [1,512,T]
};

class V5Session {
public:
    explicit V5Session(std::filesystem::path models_dir);
    explicit V5Session(V5SessionOptions options);
    ~V5Session();
    V5Session(V5Session&&) noexcept;
    V5Session& operator=(V5Session&&) noexcept;
    V5Session(const V5Session&) = delete;
    V5Session& operator=(const V5Session&) = delete;

    const std::filesystem::path& models_dir() const;
    [[nodiscard]] ComputeDevice device() const;
    [[nodiscard]] bool is_cuda() const;
    // 实际使用的 cfm 后端：true = cfm_cuda.pt（GPU），false = cfm.pt（CPU）
    [[nodiscard]] bool cfm_on_gpu() const;
    // 模型目录 meta.json 记录的 CFM 变体（含默认条目；为空 = 该目录不支持运行时 steps/cfg 切换）
    [[nodiscard]] std::vector<gsv::model::CfmVariant> cfm_variants() const;
    // 当前生效的 CFM 图文件名（cfm.pt / cfm_cuda.pt / cfm_s{steps}_c{cfg}.pt；未加载时为空）
    [[nodiscard]] std::string active_cfm_variant() const;
    // 模型是否已就绪（构造时只解析路径，首次使用时加载）
    void warm_up();  // 预加载全部模块（GUI 启动时可调用，避免首请求慢）

    // 种子：CPU 生成器 +（CUDA 时）所有 CUDA 生成器；多 chunk 调用时只在开头调一次
    void seed(std::int64_t seed, bool fresh_reference = false);

    // 参考音预处理：ref16k -> ssl -> codes；ref32k -> ge,mel2；codes+phones0+ge -> fea_ref
    // ssl_silence_samples 默认 9600（TTS.py:908 quirk）
    ReferenceCache prepare_reference(const torch::Tensor& ref16k, const torch::Tensor& ref32k,
                                     const torch::Tensor& phones0,
                                     std::int64_t ssl_silence_samples = 9600);
    torch::Tensor prepare_vocoder_mel(const torch::Tensor& ref32k);

    // 目标文本合成（复用常驻模块与参考缓存）。inputs.ref16k/ref32k 不使用。
    PipelineOutput synthesize(const ReferenceCache& reference, const PipelineInputs& inputs,
                              const PipelineOptions& options);
    void synthesize_semantic_stream(const ReferenceCache& reference, const PipelineInputs& inputs,
                                    const SemanticStreamingOptions& settings, const PipelineOptions& options,
                                    std::stop_token stop);

    // ---- batch T2S（阶段 1：官方 TTS.run 的批采样路径，见 docs/batch_infer_design.md）----
    // <models_dir>/t2s_batch.pt 是否存在（tools/py/export_v5.py --batch 导出；不加载）
    [[nodiscard]] bool batch_t2s_available() const;
    // 一次前向给 B 个文本 chunk 出 pred_semantic（t2s_batch.pt / GPU 时 t2s_batch_gpu_half.pt，
    // CPU fp32 或 CUDA fp32/fp16——task-34；图权重为 buffer，device/dtype 动态）。
    // RNG 约定与串行路径一致：调用方在整次 run 开始处 seed 一次（pipeline_options.reseed=false）。
    BatchT2SResult run_batch_t2s(const ReferenceCache& reference, const BatchT2SRequest& request);
    torch::Tensor predict_semantic(const ReferenceCache& reference, const PipelineInputs& inputs,
                                   const PipelineOptions& options);
    // 跳过 T2S，直接用 pred_semantic [1,1,T] 跑 encp/CFM/vocoder（batch 路径逐 chunk 调用）。
    PipelineOutput synthesize_from_semantic(const ReferenceCache& reference, const PipelineInputs& inputs,
                                            const torch::Tensor& pred_semantic, const PipelineOptions& options);

    // 已加载模块的估算内存（MB），日志用
    double resident_megabytes() const;

    // fp16 是否实际生效（任意模块为 half 即 true）
    [[nodiscard]] bool fp16_active() const;
    // 实际模块 dtype 摘要（如 "ssl=half vq=half bridge=half s2=half vocoder=half; s1/cfm=float"）
    [[nodiscard]] std::string fp16_summary() const;

private:
    // synthesize 的公共实现：pred_semantic_override 非空时跳过 T2S（batch 路径用）。
    PipelineOutput synthesize_impl(const ReferenceCache& reference, const PipelineInputs& inputs,
                                   const PipelineOptions& options,
                                   const torch::Tensor* pred_semantic_override);

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace gsv::pipeline

}
