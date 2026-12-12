module;
#include "device.h"

module voc.inference.backends.ggml.execution;
import std;
import voc.inference.backends.ggml.cpu_graph;

namespace voc::ggml {
std::shared_ptr<Device> cuda_backend() {
    initialize();
    auto device = std::make_shared<Device>();
    device->handle.reset(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr));
    if (!device->handle) throw std::runtime_error("无法初始化 FunASR CUDA 后端");
    return device;
}
}
