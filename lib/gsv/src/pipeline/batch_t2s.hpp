// ============================================================================
// gsv_cpp —— src/pipeline/batch_t2s.hpp
//
// 使用 <models>/t2s_batch.pt 的预填充和单步解码，由 C++ 缩减活动批次。
// 支持单步解码的图按源项目 eager 规则裁剪结果。只有 forward 的旧图沿用完整前向。
//
//   inputs : all_phones[B,Lmax] int64（左侧 pad 0） / all_phones_len[B] int64
//            all_bert[B,1024,Lmax] fp32（左侧 pad 0） / prompt_semantic[B,Tp] int64
//            top_k:int / top_p:double / temperature:double / repetition_penalty:double
//   outputs: tokens[B,Tmax] int64（左侧 pad 0，每行末尾 counts[i] 个是有效语义 token）
//            counts[B] int64
//
// 约定：RNG 由调用方在整次 run 开始处 seed 一次（与串行 t2s.pt 路径的
// "set_seed + pipeline_options.reseed=false" 约定一致）；本类不做 seed。
// 设备：CPU fp32（默认）或 CUDA（fp32 / fp16）——task-34 阶段 2（已实现，见 BatchT2SOptions）：
//   * 导出图权重全部是 register_buffer + 常量从输入派生（device/dtype 动态），可 .to(cuda)/.half()；
//   * CUDA 时优先加载 <models>/t2s_batch_gpu_half.pt（与 t2s_batch.pt 同一图，缺失则回退 t2s_batch.pt）；
//   * GPU 加载/迁移失败时自动回退 CPU fp32 并 warn（不影响可用性）。
// ============================================================================
#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace gsv::model { class GptCheckpoint; }

namespace gsv::pipeline {

struct BatchT2SItem {
    torch::Tensor phones1;  // [1,Ti] int64  目标文本音素
    torch::Tensor bert1;    // [Ti,1024] fp32 目标文本音素级 BERT
};

struct BatchT2SRequest {
    torch::Tensor prompt_semantic;  // [1,Tp] int64（参考音语义 token；内部 expand 到 B 行）
    torch::Tensor phones0;          // [1,T0] int64（参考文本音素）
    torch::Tensor bert0;            // [T0,1024] fp32（参考文本 BERT）
    std::vector<BatchT2SItem> items;
    std::int64_t top_k = 15;
    double top_p = 1.0;
    double temperature = 1.0;
    double repetition_penalty = 1.35;
    bool use_flash_attention = true;
    bool use_cuda_graph = false;
};

struct BatchT2SResult {
    std::vector<torch::Tensor> pred_semantic;  // 每项 [1,1,T] int64（与串行 t2s.pt 同口径）
    std::vector<std::int64_t> token_counts;    // 每项有效 token 数
    double seconds = 0.0;
    std::int64_t max_len = 0;
    std::int64_t decode_rows = 0;          // 含预填充的实际行数
    std::int64_t unpruned_decode_rows = 0; // 相同步数下固定批宽会计算的行数
};

// GPU/CPU 选择（task-34）。默认 = 阶段 1 行为（CPU fp32）。
struct BatchT2SOptions {
    std::filesystem::path models_dir;
    std::shared_ptr<const gsv::model::GptCheckpoint> gpt_checkpoint;
    bool use_cuda = false;       // true = 图搬 CUDA（需 CUDA 构建；失败回退 CPU）
    bool half = false;           // 仅在 use_cuda 时有效：权重转 half（fp16）
    int device_index = 0;
    bool prefer_gpu_graph = true;  // CUDA 时优先 t2s_batch_gpu_half.pt（缺失回退 t2s_batch.pt）
};

class BatchT2S {
public:
    explicit BatchT2S(BatchT2SOptions options);
    explicit BatchT2S(std::filesystem::path models_dir) : BatchT2S(BatchT2SOptions{std::move(models_dir)}) {}
    ~BatchT2S();
    BatchT2S(BatchT2S&&) noexcept;
    BatchT2S& operator=(BatchT2S&&) noexcept;
    BatchT2S(const BatchT2S&) = delete;
    BatchT2S& operator=(const BatchT2S&) = delete;

    // t2s_batch.pt（或 GPU 变体）是否存在（不加载）
    [[nodiscard]] bool available() const;
    [[nodiscard]] std::filesystem::path module_path() const;
    // 实际生效的设备/精度（加载后有效；加载前按 options 预估）：用于日志/诊断
    [[nodiscard]] bool using_gpu() const;
    [[nodiscard]] bool using_half() const;
    [[nodiscard]] std::string device_note() const;
    // 加载图（第一次 run 也会自动加载）
    void warm_up();
    [[nodiscard]] bool loaded() const;
    [[nodiscard]] double resident_megabytes() const;

    // 跑一个 batch（items.size() >= 1）。异常用 std::runtime_error 抛出。
    BatchT2SResult run(const BatchT2SRequest& request);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace gsv::pipeline
