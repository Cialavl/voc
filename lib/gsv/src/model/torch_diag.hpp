// ============================================================================
// gsv_cpp —— src/model/torch_diag.hpp
//
// M0 遗留的 torch 级自检命令（从 main.cpp 挪进来，保证 main.cpp 不直接依赖 torch）：
//   run_selftest()  —— 静态 LibTorch 链接 / CPU 算子 / 后端探测
//   run_jit_probe() —— 加载一个 TorchScript 模块并做一次前向（验证导出/加载版本兼容）
// ============================================================================
#pragma once

#include <filesystem>

namespace gsv::model {

// 退出码：0 通过 / 1 失败
int run_selftest();
int run_jit_probe(const std::filesystem::path& module_path);

}  // namespace gsv::model
