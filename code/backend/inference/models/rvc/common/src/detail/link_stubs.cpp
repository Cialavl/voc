module;
// link_stubs.cpp —— 静态链接 libtorch 的补丁符号。
//
// 与 voc/tvlib 的 src/detail/link_stubs.cpp 保持一致（同一套 libtorch 静态包）：
//   1) CUPTI / Kineto：torch_cpu 的 profiler 无条件引用 CUPTI 符号，本工程不启用
//      profiler，这里给出最小定义，避免依赖 cupti64_*.dll。
//   2) fmt::vwindows_error：torch_cuda.lib(c10_cuda) 引用，torch_cpu 已内嵌 fmt，
//      再链 fmt.lib 会重复定义，这里只补这一个符号。
//   3) mimalloc：mt 里的 mimalloc.lib 通过 .CRT$XLB 在 CRT 之前注册 TLS 回调，
//      进程启动即崩；c10 只用 mi_malloc_aligned / mi_free 两个符号，这里用 CRT
//      对齐分配器等价实现，不链接 mimalloc.lib。
//
// 注意：libtorch 内嵌 fmt 12.2.1，inline namespace 为 v12；改动前先核对
// ${LIBTORCH_ROOT}/include/fmt/base.h 的 FMT_VERSION。

#include <fmt/format.h>

#include <cstddef>
#include <cstdlib>
#include <malloc.h>

module rvc.engine;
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

void mi_free(void* pointer) {
    _aligned_free(pointer);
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
