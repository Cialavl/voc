// ============================================================================
// src/pipeline/v5_session.hpp —— v5 常驻推理会话（M3 性能：模块只加载一次）
//
// run_v5_pipeline 每次调用都重新加载 7 个模块（ssl/cfm 等合计 ~3.5GB），对 GUI / 多请求
// 场景太慢。V5Session 把模块常驻内存，并把「参考音预处理」单独抽出来（可缓存复用：
// 同一参考音 + 参考文本的 ssl/codes/ge/mel2/fea_ref 只算一次）。
//
// 内存：全部模块常驻约 2.2GB（不含 bert，bert 由调用方按需加载），31GB 机器无压力。
// ============================================================================
#pragma once
#include <stop_token>

#include "model/model_set.hpp"
#include "pipeline/batch_t2s.hpp"
#include "pipeline/v5_pipeline.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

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

struct ReferenceCache {
    torch::Tensor ssl;      // [1,768,T50]
    torch::Tensor codes;    // [T25] int64
    torch::Tensor ge;       // [1,512,1]
    torch::Tensor mel2;     // [1,100,T]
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
