# ---- AOTI 静态模型：导出包生成的 wrapper/kernel 直接编进库（运行时不再加载 .pyd / 不需要 torch_cpu.dll）----
set(TVLIB_AOTI_STATIC_DIR "${CMAKE_CURRENT_LIST_DIR}/aoti_static")
set(TVLIB_AOTI_STATIC_SOURCES
    "${TVLIB_AOTI_STATIC_DIR}/dit_lt256_wrapper.cpp"
    "${TVLIB_AOTI_STATIC_DIR}/dit_lt256_kernel.cpp"
    "${TVLIB_AOTI_STATIC_DIR}/dit_lt256_kernel_avx2.cpp"
    "${TVLIB_AOTI_STATIC_DIR}/dit_lt256_dispatch.cpp"
    "${TVLIB_AOTI_STATIC_DIR}/dit_lt256_consts.cpp")
foreach (src_ IN LISTS TVLIB_AOTI_STATIC_SOURCES)
    if (NOT EXISTS "${src_}")
        message(FATAL_ERROR "缺少内编 AOTI 静态模型源码：${src_}")
    endif ()
endforeach ()
message(STATUS "tvlib: 内编 AOTI 静态模型（LT=256/TL=256，AVX512 + AVX2 双内核按 CPU 分发，运行时不依赖 torch_cpu.dll）")

target_sources(tvlib PRIVATE ${TVLIB_AOTI_STATIC_SOURCES}
    "${CMAKE_CURRENT_LIST_DIR}/aoti_static_runner.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/dit.cpp"
    PRIVATE FILE_SET CXX_MODULES BASE_DIRS "${CMAKE_CURRENT_LIST_DIR}" FILES
    "${CMAKE_CURRENT_LIST_DIR}/aoti_runner.ixx"
    "${CMAKE_CURRENT_LIST_DIR}/dit.ixx")
target_sources(tvlib_detail_modules PUBLIC FILE_SET CXX_MODULES BASE_DIRS "${CMAKE_CURRENT_LIST_DIR}"
    FILES "${TVLIB_AOTI_STATIC_DIR}/dit_lt256_dispatch.ixx")

# 生成的 wrapper/kernel 需要各自的编译选项（与 AOTI 导出的原编译参数一致）。

set(TVLIB_AOTI_KERNEL_AVX512 "${TVLIB_AOTI_STATIC_DIR}/dit_lt256_kernel.cpp")
set(TVLIB_AOTI_KERNEL_AVX2 "${TVLIB_AOTI_STATIC_DIR}/dit_lt256_kernel_avx2.cpp")
set_source_files_properties("${TVLIB_AOTI_KERNEL_AVX512}" PROPERTIES
    COMPILE_OPTIONS "/arch:AVX512;/DCPU_CAPABILITY_AVX512;/DCPU_CAPABILITY=AVX512;/openmp")
set_source_files_properties("${TVLIB_AOTI_KERNEL_AVX2}" PROPERTIES
    COMPILE_OPTIONS "/arch:AVX2;/DCPU_CAPABILITY_AVX2;/DCPU_CAPABILITY=AVX2;/openmp")
set_source_files_properties("${TVLIB_AOTI_STATIC_DIR}/dit_lt256_wrapper.cpp" PROPERTIES
    COMPILE_OPTIONS "/openmp;/DUSE_MMAP_EXTERNAL")
