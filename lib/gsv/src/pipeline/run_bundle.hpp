// ============================================================================
// gsv_cpp —— src/pipeline/run_bundle.hpp
//
// 任务 B：--run-bundle
//   bundle 是 Python 侧用 torch.save(dict) 落盘的「输入 + 参考输出 + 逐块调试量」字典。
//   这里读输入 -> 跑完整 v5 管线 -> 逐项与参考输出对拍 -> 写 48k/mono/PCM16 wav。
//
// 输入与基准可分离（--reference-file）：
//   * bundle_path   提供输入（ref16k/ref32k/phones/bert/top_k/seed）
//   * reference_path 提供参考输出（ref_* 与 chunk*_*）；为空表示与 bundle_path 同一个文件
//   默认 bundle 文件名是 bundle_eager.pt（eager Python 管线产出的 ground truth），
//   也可用 --run-bundle <path> 显式指定；--reference-file 可再单独指定基准文件。
// ============================================================================
#pragma once

#include <filesystem>

namespace gsv::pipeline {

struct RunBundleOptions {
    std::filesystem::path bundle_path;     // 输入 bundle（torch.save(dict)）
    std::filesystem::path reference_path;  // 参考输出 bundle；为空 = 同 bundle_path
    std::filesystem::path models_dir;      // 8 个 TorchScript 模块所在目录
    std::filesystem::path out_wav;         // 输出 wav（48 kHz / mono / PCM16）
    bool strict = false;                   // true = 用 M1 原始口径 1e-5/1e-4
};

// 退出码：0 全部通过（Parity 口径）/ 1 有不一致或异常
int run_bundle(const RunBundleOptions& options);

}  // namespace gsv::pipeline
