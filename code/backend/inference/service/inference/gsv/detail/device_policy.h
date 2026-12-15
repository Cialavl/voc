#pragma once

// GSV 合成 GPU ABI 的设备策略映射（纯规则，可离线回归测试）。
//
// 契约（R14）：
//   * 请求的 device_index / automatic_device 必须原样跨 ABI 交给插件；插件不得在
//     请求已指定设备时把 automatic_device 重置为 true。
//   * automatic_device=true：由插件解析最优 CUDA 卡；device_index 仅作为提示。
//   * automatic_device=false：严格使用 device_index（显式 cuda:N）。
//   * 旧插件没有设备策略入口：自动请求保持旧行为（插件自选）；显式请求必须返回
//     明确错误，不能静默改成自动选择，否则用户指定的卡号被静默忽略。
//
// 注意：本头被模块实现单元（gsv/session.cpp）在模块 purview 内 #include，因此
// 不允许包含任何标准头或使用 std 类型（否则会把 std 引入模块 purview，触发
// C2953/C1116 重定义）。失败原因是枚举 + 静态文案/编号，具体格式化由调用方
// 在自己的模块/实现里完成。

namespace voc::inference::detail {

inline constexpr int kGsvMaxCudaDeviceIndex = 31;

// 失败原因码：None=可执行；InvalidDeviceIndex=编号越界（用 invalid_index 格式化）；
// PluginUnsupported=旧插件没有设备策略入口（显式设备请求必须报错，不静默改自动）。
enum class GsvGpuDevicePolicyError { None, InvalidDeviceIndex, PluginUnsupported };

struct GsvGpuDevicePolicy {
    bool ok = false;
    bool automatic_device = true;
    int device_index = 0;
    GsvGpuDevicePolicyError error = GsvGpuDevicePolicyError::None;
    int invalid_index = 0;          // error==InvalidDeviceIndex 时为被拒绝的编号
    const char* message = nullptr;  // 静态文案（不依赖 std），由调用方转成用户文本
};

inline GsvGpuDevicePolicy map_synthesis_gpu_device_policy(int device_index, bool automatic_device,
                                                          bool plugin_supports_device_policy) {
    GsvGpuDevicePolicy policy;
    policy.automatic_device = automatic_device;
    policy.device_index = device_index;
    if (automatic_device) {
        policy.ok = true;
        return policy;
    }
    if (device_index < 0 || device_index > kGsvMaxCudaDeviceIndex) {
        policy.error = GsvGpuDevicePolicyError::InvalidDeviceIndex;
        policy.invalid_index = device_index;
        policy.message = "CUDA 设备编号无效";
        return policy;
    }
    if (!plugin_supports_device_policy) {
        policy.error = GsvGpuDevicePolicyError::PluginUnsupported;
        policy.message = "当前 voc_torch_gpu.dll 不支持指定 CUDA 设备编号，请更新 GPU 模块或改选自动设备";
        return policy;
    }
    policy.ok = true;
    return policy;
}

} // namespace voc::inference::detail
