// 使用「CPU + CUDA 合并包」但主 exe 走 CPU 时，补齐 ggml.lib 里 CUDA 后端注册的引用。
// ggml/src/ggml-backend-reg.cpp 在 GGML_USE_CUDA 构建时会调用 ggml_backend_cuda_reg()，
// 其实现位于 ggml-cuda.lib；主 exe 不链 CUDA 库，因此这里给一个空实现。
// 运行期 register_backend(nullptr) 会直接返回（源码第一行即 if (!reg) return;），
// 不会加载 CUDA、不会让 exe 产生 CUDA DLL 依赖；CUDA 后端由 voc_gpu.dll 自己的副本提供。
#include <ggml-backend.h>

extern "C" ggml_backend_reg_t ggml_backend_cuda_reg(void) { return nullptr; }
