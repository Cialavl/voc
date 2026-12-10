// ============================================================================
// gsv_cpp —— src/pipeline/sdpa_probe.hpp
//
// --sdpa-probe：在 CUDA 上对 LibTorch SDPA 的四种后端做计时 + 数值对比，
// 用来回答「C++ SDPA 是否已经命中 CUDA flash/mem-efficient kernel、与官方 flash-attn 差在哪」。
// 本头文件不 include torch（main.cpp 可用）；CPU 构建直接打印跳过信息。
// ============================================================================
#pragma once

namespace gsv::pipeline {

int run_sdpa_probe(int device_index);

}  // namespace gsv::pipeline
