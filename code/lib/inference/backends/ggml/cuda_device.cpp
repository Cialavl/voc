#include "lib/inference/backends/ggml/cuda_device.h"

#include <cuda_runtime.h>

namespace voc::gpu {

bool cuda_device_available(std::string& error) {
    int count = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status != cudaSuccess) {
        error = std::string("cudaGetDeviceCount 失败：") + cudaGetErrorString(status);
        return false;
    }
    if (count <= 0) {
        error = "没有可用的 CUDA 设备";
        return false;
    }
    return true;
}

} // namespace voc::gpu
