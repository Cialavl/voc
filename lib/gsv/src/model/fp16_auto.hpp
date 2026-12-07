// ============================================================================
// gsv_cpp —— src/model/fp16_auto.hpp
//
// fp16 自动决策（对齐官方 config.py:162-209::get_device_dtype_sm 的显存/算力规则）：
//   mem_gb = total_memory_GiB + 0.4
//   sm     = major + minor/10
//   * 无 CUDA / sm<5.3 / mem_gb<4          → CPU + fp32（官方直接回退 CPU；本引擎设备选择保持
//                                            调用方显式 use_cuda，只把 dtype 退回 fp32）
//   * sm==6.1 或 GTX16 系（sm7.5）           → CUDA + fp32（官方：fp16 在这两类卡上反而慢）
//   * sm>6.1 且 mem_gb>=4                   → CUDA + fp16
// 该头文件不依赖 torch，便于 CPU-only 构建也链接。
// ============================================================================
#pragma once

#include <string>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

namespace gsv::model {

struct Fp16AutoDecision {
    bool fp16 = false;
    std::string reason;      // 中文决策依据（写日志/报告）
    bool cuda_available = false;
    int index = 0;
    int sm_major = 0;
    int sm_minor = 0;
    double total_memory_gb = 0.0;  // 未加 0.4 的物理显存 GiB
};

// use_cuda=false 时恒 fp16=false（官方 CPU 强制 is_half=false）。
Fp16AutoDecision resolve_fp16_auto(bool use_cuda, int device_index);
struct CudaDeviceInfo {
    int index, major, minor;
    std::uint64_t memory_bytes;
    std::string name;
};
Fp16AutoDecision select_inference_device(std::span<const CudaDeviceInfo> devices);
struct InferenceDevice {
    bool cuda = false;
    int index = 0;
    std::optional<bool> automatic_half;
};
InferenceDevice parse_inference_device(std::string_view text);

}  // namespace gsv::model
