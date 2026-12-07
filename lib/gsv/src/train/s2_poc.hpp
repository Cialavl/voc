// ============================================================================
// gsv_cpp —— src/train/s2_poc.hpp
//
// M5-a POC：S2（SoVITS v5turbo / SynthesizerTrnV3）训练前向 = 可微 TorchScript 的
// C++ 训练链路验证入口。
//   --train-poc-s2 [--models <dir>]
// 目录下需要 tools/py/export_s2_train.py 的四个产物：
//   s2_train_fwd.pt / s2_train_probe.pt / s2_config.json / (s2_export_meta.json 只人读)
// ============================================================================
#pragma once

#include <filesystem>

namespace gsv::train {

struct S2PocOptions {
    // --models 指定的目录（默认 <工程根>/out/models/train）
    std::filesystem::path models_dir;
};

// 返回 0：全部校验通过；1：有校验项失败（详细结果已打印）；异常由 main 统一兜底
int run_s2_poc(const S2PocOptions& options);

}  // namespace gsv::train
