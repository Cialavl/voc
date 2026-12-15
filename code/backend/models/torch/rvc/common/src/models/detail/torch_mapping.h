#pragma once

// 私有 Torch 映射：只在 RVC 后端实现内部使用，不进入任何公开 include 或服务合同。
// 值转换保持 1:1 语义，不改变 Torch 侧调用的设备/精度或校验顺序。
//
// 非模块私有头：调用方需先包含 Torch 头、import std 与 import rvc.runtime。

namespace rvc::detail {

inline torch::Device to_torch(Device device) {
    switch (device.kind) {
        case DeviceKind::Cpu:
            return torch::kCPU;
        case DeviceKind::Cuda:
            if (device.has_index()) {
                return torch::Device(torch::kCUDA, static_cast<c10::DeviceIndex>(device.index));
            }
            // 保持 torch::Device(torch::kCUDA) 的“当前 CUDA 设备”语义（index 未指定）。
            return torch::Device(torch::kCUDA);
    }
    throw std::invalid_argument("不支持的 RVC 设备类型");
}

inline Device from_torch(const torch::Device& device) {
    if (device.is_cpu()) return Device::cpu();
    if (device.is_cuda()) {
        if (device.has_index()) {
            return Device::cuda(static_cast<DeviceIndex>(device.index()));
        }
        return Device::cuda();
    }
    throw std::invalid_argument("不支持的 RVC 设备类型：" + device.str());
}

inline torch::ScalarType to_torch(DataType dtype) {
    switch (dtype) {
        case DataType::Float32: return torch::kFloat32;
        case DataType::Float16: return torch::kFloat16;
    }
    throw std::invalid_argument("不支持的 RVC 数据类型");
}

inline DataType from_torch(torch::ScalarType dtype) {
    if (dtype == torch::kFloat32) return DataType::Float32;
    if (dtype == torch::kFloat16) return DataType::Float16;
    throw std::invalid_argument("不支持的 RVC 数据类型");
}

}  // namespace rvc::detail
