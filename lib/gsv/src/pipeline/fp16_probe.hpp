// ============================================================================
// gsv_cpp —— src/pipeline/fp16_probe.hpp
//
// 模块级 fp16 验证（--fp16-probe）：用 <models>/probe 下的固定输入，把每个模块分别在
// CUDA fp32 / CUDA fp16 下前向，比较 max_abs / SNR / corr（整数输出比较全等率）。
// 不加载完整会话、不依赖 RNG，因此结果可复现；用于回答「哪些图支持 half、哪些必须回退 fp32」。
// ============================================================================
#pragma once

#include <filesystem>

namespace gsv::pipeline {

struct Fp16ProbeOptions {
    std::filesystem::path models_dir;  // 含 8 个 .pt 与 probe/ 的模型目录
    std::filesystem::path probe_dir;   // 探针目录；空 = <models_dir>/probe
    int device_index = 0;              // CUDA 设备序号
};

// 退出码：0 = 全部 case 跑完（含 HALF-UNSUPPORTED 的如实记录）；1 = 有意外失败；2 = 参数/环境错误
int run_fp16_probe(const Fp16ProbeOptions& options);

}  // namespace gsv::pipeline
