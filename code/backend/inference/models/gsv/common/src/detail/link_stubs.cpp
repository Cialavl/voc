module;
// ============================================================================
// src/detail/link_stubs.cpp —— 静态链接 libtorch 的必要补丁符号
//
// 来源：code\lib\tvlib\src\detail\link_stubs.cpp
// （同一份 /MT 静态 LibTorch 2.15.0 包，同一套链接参数；voc 工程已长期验证）
// 修改：仅调整文件头注释，符号定义原样保留。
//
// 为什么必须要有：
//   1) CUPTI / Kineto —— torch_cpu 的 profiler 无条件引用 CUPTI/CUDA Runtime 符号；
//      本项目不开启 profiler，用最小定义满足链接，避免 cupti64_*.dll。
//   2) fmt::v12::vwindows_error —— torch_cuda.lib 引用的符号（CPU-only 构建也用同一份补丁）。
//   3) mimalloc 的 mi_malloc_aligned / mi_free —— c10 引用；若链 mimalloc.lib 会在 CRT
//      初始化前注册 TLS 回调导致启动即 0xC0000005，这里用 CRT 对齐分配器等价实现。
// ============================================================================

#include <fmt/format.h>

#include <cstddef>
#include <cstdlib>
#include <malloc.h>

module gsv.inference;
import std;

extern "C++" {
namespace fmt {
inline namespace v12 {

std::system_error vwindows_error(int error_code, string_view fmt_str, format_args args) {
    std::string message = fmt::vformat(fmt_str, args);
    return std::system_error(error_code, std::system_category(), message);
}

}  // namespace v12
}  // namespace fmt

extern "C" {

// ---------- mimalloc ----------
void* mi_malloc_aligned(std::size_t size, std::size_t alignment) {
    return _aligned_malloc(size, alignment);
}

void mi_free(void* p) {
    _aligned_free(p);
}

// ---------- CUPTI ----------
// 参数一律忽略：这些入口只有开启 profiler 时才会被调用。
int cuptiActivityEnable(int, ...) { return 1; }
int cuptiActivityDisable(int, ...) { return 1; }
int cuptiActivityFlushAll(int, ...) { return 1; }
int cuptiActivityEnableDriverApi(int, ...) { return 1; }
int cuptiActivityEnableRuntimeApi(int, ...) { return 1; }
int cuptiActivityEnableCudaEventDeviceTimestamps(int, ...) { return 1; }
int cuptiActivityRegisterCallbacks(int, ...) { return 1; }
int cuptiActivityRegisterTimestampCallback(int, ...) { return 1; }
int cuptiActivitySetAttribute(int, ...) { return 1; }
int cuptiActivityGetNextRecord(int, ...) { return 1; }
int cuptiActivityGetNumDroppedRecords(int, ...) { return 1; }
int cuptiActivityPushExternalCorrelationId(int, ...) { return 1; }
int cuptiActivityPopExternalCorrelationId(int, ...) { return 1; }
int cuptiEnableDomain(int, ...) { return 1; }
int cuptiEnableCallback(int, ...) { return 1; }
int cuptiSubscribe(int, ...) { return 1; }
int cuptiUnsubscribe(int, ...) { return 1; }
int cuptiFinalize(int, ...) { return 1; }
int cuptiGetVersion(int* version, ...) { if (version) *version = 0; return 1; }
int cuptiGetResultString(int, const char** str, ...) { if (str) *str = "CUPTI disabled"; return 1; }
int cuptiGetCallbackName(int, unsigned, const char** name) { if (name) *name = ""; return 1; }

}  // extern "C"
} // extern "C++"
