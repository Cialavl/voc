#pragma once

// numpy .npy 读写（RVC 官方训练流程产物互操作的最小实现）。
//
// 用途：官方训练链的中间产物都是 numpy 数组：
//   - train/dataset/extract_hubert_feature.py:136-138  np.save(3_feature{256,768}/<name>.npy, feats)   float32 [T50, 256|768]
//   - train/dataset/extract_f0.py:146-156              np.save(2b-f0nsf/<name>.wav.npy, feats)          float32 [T100]（Hz）
//                                                      np.save(2a_f0/<name>.wav.npy, coarse_pit)       整型 [T100]（1..255）
//   - train/train_index.py:105-119,128-133             读 3_feature*/*.npy 拼 big_npy、写 total_fea.npy
// 为了让 C++ 训练链能直接吃官方产物、并把自有特征导出成官方可读数组，需要 npy 读写。
//
// 支持范围（够用即可，不做全 numpy 兼容）：
//   - 文件格式：v1.0（u16 头长度）/ v2.0、v3.0（u32 头长度）；
//   - 内存序：C order（fortran_order=True 直接拒绝，官方 np.save 默认 C order）；
//   - dtype（读）：'<f4' '<f8' '<i8' '<i4' '<i2' '|i1' '|u1'（大端 '>x' 拒绝）；
//     浮点 → torch::kFloat32，整型 → torch::kInt64（与官方 torch.LongTensor 语义一致）；
//   - dtype（写）：float32 → '<f4'，int64/int32 → '<i8'（官方 np 默认整型在 Linux 是 int64；
//     Windows 上是 int32，两者 np.load 后都能被 torch.LongTensor 接受）；
//   - 形状：1D / 2D（官方的 [T,C] / [T]），其它维度拒绝并报错（避免误读）。
//
// 头格式严格照 numpy.lib.format（Python numpy 2.4.6 实测一致）：
//   magic "\x93NUMPY" | u8 major | u8 minor | u16/u32 头长度 | header ASCII | 数据
//   header = "{'descr': '<f4', 'fortran_order': False, 'shape': (T, C), }" + 空格 + '\n'
//   空格填充保证 (10 + 头长度) % 64 == 0（numpy 的 64 字节对齐约定）。

#include <torch/torch.h>

#include <expected>
#include <string>

namespace rvc::train {

/// 读 .npy → CPU 张量（float32 或 int64；形状保持 1D/2D）。
std::expected<torch::Tensor, std::string> read_npy(const std::string& path);

/// 写 .npy（float32 / int64；1D/2D C order），与 np.save 同布局（Python np.load 可读）。
std::expected<void, std::string> write_npy(const std::string& path, const torch::Tensor& tensor);

}  // namespace rvc::train
