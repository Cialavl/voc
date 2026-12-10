// ============================================================================
// gsv_cpp —— src/train/s1_adam_poc.hpp
//
// M4-b POC：ScaledAdam + WarmupCosineLRSchedule 的 C++ 移植对拍入口。
//   --train-poc-s1-adam [--models <dir>]
// 目录下需要：
//   s1_train_fwd.pt      （tools/py/export_s1_train.py 产物，可微训练前向）
//   train_probe.pt       （同上：batch 输入）
//   scaledadam_ref.pt    （tools/py/scaledadam_ref.py 产物：官方 ScaledAdam 参考）
// ============================================================================
#pragma once

#include <filesystem>

namespace gsv::train {

struct S1AdamPocOptions {
    // --models 指定的目录（默认 <工程根>/out/models/train）
    std::filesystem::path models_dir;
};

// 返回 0：全部校验通过；1：有校验项失败（详细结果已打印）；异常由 main 统一兜底
int run_s1_adam_poc(const S1AdamPocOptions& options);

}  // namespace gsv::train
