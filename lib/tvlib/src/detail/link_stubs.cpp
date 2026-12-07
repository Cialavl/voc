// link_stubs.cpp —— 静态链接 libtorch 的补丁符号。
//
// 几组历史遗留问题集中在这里，务必与链接参数（/WHOLEARCHIVE + 静态 CRT）一起看：
//
// 1) CUPTI / Kineto
//    torch_cpu 的 profiler 代码无条件引用 CUPTI 与 CUDA Runtime 符号。本库只做
//    CPU 推理、从不开启 profiler，这里给出最小定义，免去 cupti64_*.dll。
//    CPU-only 构建仍会链 cudart_static.lib（只为满足 kineto 的 6 个 cudart 符号），
//    它是静态库、不产生 CUDA DLL 启动依赖，详见 CMake 里的 TVLIB_WITH_CUDA。
//    若将来启用 profiler，必须改链真实 CUPTI。
//
// 2) fmt::vwindows_error
//    torch_cuda.lib(c10_cuda driver_api.cpp) 引用该符号，而 torch_cpu.lib 已内嵌
//    fmt 的大部分实现（再链 fmt.lib 会重复定义）。这里只补这一个符号。
//
// 3) mimalloc 的 TLS 回调
//    mt 里的 mimalloc.lib 通过 .CRT$XLB 注册 TLS 回调，会在 CRT 初始化之前就初始化
//    堆，导致进程启动即 0xC0000005。c10 只用 mi_malloc_aligned / mi_free 两个符号，
//    这里用 CRT 的对齐分配器等价实现，不链接 mimalloc.lib。
//
// 这三个补丁随 tvlib 一起编进静态库；消费方只要按 README 的链接参数链上即可。

#include <fmt/format.h>

#include <cstddef>
#include <cstdlib>
#include <malloc.h>
#include <string>
#include <system_error>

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
void* mi_malloc_aligned(size_t size, size_t alignment) {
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
