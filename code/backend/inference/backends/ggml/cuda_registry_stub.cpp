module;
// CPU-only linking of a combined GGML SDK requires a CUDA registration symbol.
// ggml/src/ggml-backend-reg.cpp 在 GGML_USE_CUDA 构建时会调用 ggml_backend_cuda_reg()，
// 其实现位于 ggml-cuda.lib；主 exe 不链 CUDA 库，因此这里给一个空实现。
// 运行期 register_backend(nullptr) 会直接返回（源码第一行即 if (!reg) return;），
// CUDA 后端由统一 GPU DLL 链接的 GGML 副本提供。
#include <ggml-backend.h>

module voc.ggml.cuda_device;
import std;

extern "C" ggml_backend_reg_t ggml_backend_cuda_reg(void) { return nullptr; }
