// ============================================================================
// gsv_cpp —— src/pipeline/probe_verify.hpp
//
// 两条「探针驱动」的验证入口（本头文件不暴露 torch 类型）：
//   run_probe_verify  —— 逐层加载 8 个 TorchScript 模块，用 probe/ 下的输入前向，
//                        与 probe/ 下的参考输出比对（任务 A：--probe-verify）
//   run_probe_pipeline —— 用 probe 的输入跑完整 v5 管线（含分块），
//                        验证分块 / 滚动尾 / 模块串联与逐层中间量（bundle 之外的补充验证）
// ============================================================================
#pragma once

#include <filesystem>

namespace gsv::pipeline {

struct ProbeVerifyOptions {
    std::filesystem::path models_dir;  // 8 个 .pt 所在目录
    std::filesystem::path probe_dir;   // 探针目录；为空表示 <models_dir>/probe
    bool strict = false;               // true = 用 M1 原始口径 1e-5/1e-4（默认 = 跨实现数值一致口径）
};

struct ProbePipelineOptions {
    std::filesystem::path models_dir;
    std::filesystem::path probe_dir;
    bool strict = false;
};

// 退出码：0 全部通过 / 1 有失败
int run_probe_verify(const ProbeVerifyOptions& options);
int run_probe_pipeline(const ProbePipelineOptions& options);

}  // namespace gsv::pipeline
