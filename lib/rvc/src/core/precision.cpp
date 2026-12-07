#include "rvc/core/precision.hpp"

#include <algorithm>
#include <cctype>
#include <format>

#ifdef RVC_WITH_CUDA
#include <cuda_runtime_api.h>
#endif

namespace rvc::core {
namespace {

char ascii_lower(char value) {
    if (value >= 'A' && value <= 'Z') {
        return static_cast<char>(value - 'A' + 'a');
    }
    return value;
}

std::string lower_ascii(std::string_view text) {
    std::string out(text);
    std::ranges::transform(out, out.begin(), ascii_lower);
    return out;
}

bool equals_ignore_case(std::string_view lhs, std::string_view rhs) {
    return lhs.size() == rhs.size() && lower_ascii(lhs) == lower_ascii(rhs);
}

}  // namespace

bool CudaDeviceInfo::is_16_series() const {
    if (sm_version() != 7.5 || name.empty()) {
        return false;
    }
    // 官方 re.search(r"16\d{2}", gpu_name)：名字里出现 "16" + 两位数字（GTX 1650/1660/…）。
    for (std::size_t i = 0; i + 3 < name.size(); ++i) {
        if (name[i] == '1' && name[i + 1] == '6' && std::isdigit(static_cast<unsigned char>(name[i + 2])) != 0 &&
            std::isdigit(static_cast<unsigned char>(name[i + 3])) != 0) {
            return true;
        }
    }
    return false;
}

std::optional<PrecisionMode> parse_precision_mode(std::string_view text) {
    const std::string lowered = lower_ascii(text);
    if (lowered == "auto") return PrecisionMode::Auto;
    if (lowered == "on" || lowered == "true" || lowered == "1") return PrecisionMode::On;
    if (lowered == "off" || lowered == "false" || lowered == "0") return PrecisionMode::Off;
    return std::nullopt;
}

std::string_view precision_mode_name(PrecisionMode mode) {
    switch (mode) {
        case PrecisionMode::Auto: return "auto";
        case PrecisionMode::On: return "on";
        case PrecisionMode::Off: return "off";
    }
    return "auto";
}

CudaDeviceInfo query_cuda_device(int device_index) {
    CudaDeviceInfo info;
#ifdef RVC_WITH_CUDA
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        return info;
    }
    const int index = (device_index >= 0 && device_index < count) ? device_index : 0;
    cudaDeviceProp properties{};
    if (cudaGetDeviceProperties(&properties, index) != cudaSuccess) {
        return info;
    }
    info.available = true;
    info.name = properties.name;
    info.sm_major = properties.major;
    info.sm_minor = properties.minor;
    info.total_memory_gb =
        static_cast<double>(properties.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0);
#else
    (void)device_index;
#endif
    return info;
}

std::optional<int> select_cuda_inference_device() {
    std::optional<int> selected;
#ifdef RVC_WITH_CUDA
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) return selected;
    CudaDeviceInfo best;
    for (int index = 0; index < count; ++index) {
        const auto info = query_cuda_device(index);
        if (!info.available || info.sm_version() < 6.1 || info.total_memory_gb + 0.4 < 4.0) continue;
        if (!selected || info.sm_version() > best.sm_version() ||
            (info.sm_version() == best.sm_version() && info.total_memory_gb > best.total_memory_gb)) {
            selected = index;
            best = info;
        }
    }
#endif
    return selected;
}

PrecisionDecision resolve_precision(PrecisionMode mode, bool use_cuda, int device_index) {
    PrecisionDecision decision;
    if (!use_cuda) {
        decision.use_fp16 = false;
        decision.reason = mode == PrecisionMode::On
                              ? "CPU 设备：fp16 只在 CUDA 上可用，按官方口径退回 fp32"
                              : "CPU 设备：官方 CPU 恒 fp32";
        return decision;
    }

    decision.device = query_cuda_device(device_index);
    decision.cuda_available = decision.device.available;

    if (!decision.device.available) {
        // 设备信息读不到（无驱动 / 无 CUDA 构建）：auto 走保守 fp32，On 仍尊重显式请求。
        decision.use_fp16 = mode == PrecisionMode::On;
        decision.reason = mode == PrecisionMode::On
                              ? "CUDA 设备信息不可读，但请求显式 fp16：按 fp16 运行"
                              : "CUDA 设备信息不可读：保守选择 fp32";
        return decision;
    }

    const auto& device = decision.device;
    const double sm = device.sm_version();
    if (mode == PrecisionMode::On) {
        decision.use_fp16 = true;
        decision.reason = std::format("显式 fp16（--fp16 on）：{}（sm {:.1f}，显存 {:.2f} GiB）", device.name, sm,
                                      device.total_memory_gb);
        return decision;
    }
    if (mode == PrecisionMode::Off) {
        decision.use_fp16 = false;
        decision.reason = std::format("显式 fp32（--fp16 off）：{}（sm {:.1f}，显存 {:.2f} GiB）", device.name, sm,
                                      device.total_memory_gb);
        return decision;
    }

    // —— Auto：官方 configs/config.py:21-44 规则 ——
    const double memory_gb = device.total_memory_gb + 0.4;  // 官方 +0.4
    if (memory_gb < 4.0 || sm < 5.3) {
        decision.use_fp16 = false;
        decision.reason = std::format(
            "官方规则：显存 {:.2f} GiB(+0.4)<4 或 sm {:.1f}<5.3 → 官方落 CPU fp32（本引擎设备保持调用方选择，"
            "精度退回 fp32）",
            device.total_memory_gb, sm);
        return decision;
    }
    if (sm == 6.1 || device.is_16_series()) {
        decision.use_fp16 = false;
        decision.reason = std::format("官方规则：{} sm {:.1f} → CUDA fp32{}", device.name, sm,
                                      device.is_16_series() ? "（GTX 16 系）" : "（Pascal SM 6.1）");
        return decision;
    }
    if (sm > 6.1) {
        decision.use_fp16 = true;
        decision.reason = std::format("官方规则：{} sm {:.1f}>6.1 且显存 {:.2f} GiB 满足 ≥4 → CUDA fp16",
                                      device.name, sm, device.total_memory_gb);
        return decision;
    }
    decision.use_fp16 = false;
    decision.reason = std::format("官方规则未命中（sm {:.1f}）→ CUDA fp32", sm);
    return decision;
}

}  // namespace rvc::core
