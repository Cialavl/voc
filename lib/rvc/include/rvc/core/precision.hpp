#pragma once
// fp16 推理三态 + 官方设备/精度规则（configs/config.py:21-44::get_device_dtype_sm 的 C++ 等价）。
//
// 官方规则（RVC commit 81eed5e）：
//   mem_gb = total_memory_bytes / 1024^3 + 0.4
//   sm     = major + minor / 10
//   * 无 CUDA / sm < 5.3 / mem_gb < 4      → CPU + fp32
//   * sm == 6.1 或 GTX 16 系（sm 7.5）      → CUDA + fp32（fp16 反而慢）
//   * sm > 6.1 且 mem_gb >= 4              → CUDA + fp16
//
// 本实现与 GPT-SoVITS 引擎（gsv_cpp/src/model/fp16_auto.cpp）保持同一口径：设备选择仍由调用方
// 显式 use_cuda 决定（不在库内偷偷换设备），只有 dtype 按官方规则退回 fp32，并在 reason 里注明。
//
// 该头文件不依赖 torch，CPU-only 构建（voc 主 exe）也可直接 include。
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace rvc::core {

/// 推理精度三态（官方本身只有自动规则；On/Off 是本实现的显式覆盖开关）：
///   Auto = 按官方 GPU 规则选 fp16/fp32（CPU 恒 fp32）；
///   On   = 强制 fp16（仅 CUDA 有效；CPU 上调用方降级 fp32 并提示）；
///   Off  = 强制 fp32。
enum class PrecisionMode { Auto, On, Off };

/// 解析 "auto" / "on" / "off"（大小写不敏感；也接受 "true"/"false" 便于旧配置迁移）。
std::optional<PrecisionMode> parse_precision_mode(std::string_view text);

/// "auto" / "on" / "off"。
std::string_view precision_mode_name(PrecisionMode mode);

/// 调用方选中的 CUDA 设备信息。解码失败（无 CUDA 构建 / 无驱动 / 无设备）时 available=false。
struct CudaDeviceInfo {
    bool available = false;
    std::string name;
    int sm_major = 0;
    int sm_minor = 0;
    double total_memory_gb = 0.0;   // 物理显存 GiB（未加官方 +0.4）

    double sm_version() const { return static_cast<double>(sm_major) + static_cast<double>(sm_minor) / 10.0; }
    /// 官方 is_16_series：名字里出现 16xx 且 sm == 7.5（GTX 1650/1660 等）。
    bool is_16_series() const;
};

/// cudaGetDeviceProperties 包装；device_index 越界时回退 0。
CudaDeviceInfo query_cuda_device(int device_index = 0);

/// Select the eligible CUDA device with the highest SM version and memory.
std::optional<int> select_cuda_inference_device();

struct PrecisionDecision {
    bool use_fp16 = false;
    /// 一行中文决策依据（写日志 / 报告）。
    std::string reason;
    bool cuda_available = false;
    CudaDeviceInfo device;
};

/// 官方 get_device_dtype_sm 的 dtype 部分：
///   use_cuda=false            → fp32（官方 CPU 恒 fp32）；
///   mode=On/Off               → 强制；auto 按上面的显存/算力规则。
PrecisionDecision resolve_precision(PrecisionMode mode, bool use_cuda, int device_index = 0);

}  // namespace rvc::core
