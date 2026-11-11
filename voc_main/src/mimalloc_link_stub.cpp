// mimalloc_link_stub.cpp
// mt 里的 mimalloc.lib 在静态链接进 exe 时会通过 .CRT$XLB 注册 TLS 回调
// (_mi_tls_callback_pre / _mi_tls_callback_post)，在 CRT 初始化之前就去初始化
// mimalloc 堆，导致进程启动即 0xC0000005（崩在 ntdll!RtlAllocateHeap）。
// c10 只用到 mi_malloc_aligned / mi_free 两个符号，这里用 CRT 的 aligned
// allocator 提供等价实现，不再链接 mimalloc.lib。

#include <cstddef>
#include <malloc.h>

extern "C" {

void* mi_malloc_aligned(size_t size, size_t alignment) {
    return _aligned_malloc(size, alignment);
}

void mi_free(void* p) {
    _aligned_free(p);
}

}  // extern "C"
