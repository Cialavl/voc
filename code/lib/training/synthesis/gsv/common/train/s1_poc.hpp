// ============================================================================
// gsv_cpp —— src/train/s1_poc.hpp
//
// M4-a POC：S1（GPT/AR）训练前向的 C++ autograd 验证入口。
//   --train-poc [--models <dir>]
// 目录下需要 tools/py/export_s1_train.py 的三个产物：
//   s1_train_fwd.pt / train_probe.pt / config.json
// ============================================================================
#pragma once

#include <filesystem>

namespace gsv::train {

struct S1PocOptions {
    // --models 指定的目录（默认 <工程根>/out/models/train）
    std::filesystem::path models_dir;
};

// 返回 0：全部校验通过；1：有校验项失败（详细结果已打印）；异常由 main 统一兜底
int run_s1_poc(const S1PocOptions& options);

}  // namespace gsv::train
