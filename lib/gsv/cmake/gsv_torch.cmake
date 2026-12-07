# ============================================================================
# gsv_torch.cmake —— LibTorch（C:\Cpp_Libs/mt 的 2.15.0 /MT 静态包）链接封装
#
# 关键事实（与 voc/code 完全相同的一套，踩过的坑不要重踩）：
#   1) 静态包只提供 /MT；/MD 或 /MTd 会 CRT 冲突。
#   2) 静态链接 libtorch 必须 /WHOLEARCHIVE:torch.lib torch_cpu.lib c10.lib，
#      否则大量注册表/模板实例被链接器丢弃，运行期找不到算子。
#   3) torch_cpu 的 profiler 无条件引用 CUPTI、c10 引用 mimalloc 的 mi_*；
#      这些符号由 src/detail/link_stubs.cpp 提供，不要链 mimalloc.lib / cupti.lib。
#   4) CPU-only 构建仍链 cudart_static.lib（只为满足 kineto 的 6 个 cudart 符号）；
#      它是静态库，内部延迟加载 nvcuda.dll，不给 exe 增加 CUDA DLL 启动依赖。
#   5) 需要 CUDA 推理时用 -DGSV_WITH_CUDA=ON 单独构建 GPU 模块（主 exe 保持 CPU）。
# ============================================================================

set(CPP_LIBS_ROOT  "C:/Cpp_Libs/mt/lib/Release" CACHE PATH "Cpp_Libs 预编译库根目录")
set(LIBTORCH_ROOT  "${CPP_LIBS_ROOT}/libtorch"  CACHE PATH "LibTorch（/MT 静态）")
set(CUDA_LIB_DIR   "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.3/lib/x64" CACHE PATH "CUDA 静态库目录")
get_filename_component(CUDA_ROOT "${CUDA_LIB_DIR}/../.." ABSOLUTE)
set(CUDA_INCLUDE_DIR "${CUDA_ROOT}/include" CACHE PATH "CUDA 头文件目录")
set(ONEMPI_LIB_DIR "C:/Program Files (x86)/Intel/oneAPI/compiler/latest/lib" CACHE PATH "Intel OpenMP 目录")

if (EXISTS "${CPP_LIBS_ROOT}/OpenBLAS-dynarch/lib")
    set(OPENBLAS_ROOT "${CPP_LIBS_ROOT}/OpenBLAS-dynarch" CACHE PATH "OpenBLAS 根目录（优先 DYNAMIC_ARCH 多架构包）")
else ()
    set(OPENBLAS_ROOT "${CPP_LIBS_ROOT}/OpenBLAS" CACHE PATH "OpenBLAS 根目录")
endif ()

foreach (required IN ITEMS
        "${LIBTORCH_ROOT}/include/torch/csrc/api/include/torch/torch.h"
        "${LIBTORCH_ROOT}/include/fmt/format.h"
        "${LIBTORCH_ROOT}/lib/torch.lib"
        "${LIBTORCH_ROOT}/lib/torch_cpu.lib"
        "${LIBTORCH_ROOT}/lib/c10.lib"
        "${OPENBLAS_ROOT}/lib/openblas.lib"
        "${CPP_LIBS_ROOT}/Boost/lib/libboost_locale-vc145-mt-s-x64-1_91.lib"
        "${CUDA_LIB_DIR}/cudart_static.lib")
    if (NOT EXISTS "${required}")
        message(FATAL_ERROR "缺少依赖：${required}（用 -D<变量>=<路径> 覆盖默认值）")
    endif ()
endforeach ()

option(GSV_WITH_CUDA "链接 libtorch CUDA 部分（主 exe 默认 OFF：启动不依赖 CUDA DLL）" OFF)
if (GSV_WITH_CUDA)
    message(STATUS "gsv_torch: 链接 CUDA 部分（exe 启动需要 CUDA DLL，仅 GPU 模块使用）")
else ()
    message(STATUS "gsv_torch: CPU-only（不链 torch_cuda/cublas/cudnn；cudart_static 仅满足 kineto 符号）")
endif ()

add_library(gsv_torch INTERFACE)
target_include_directories(gsv_torch SYSTEM INTERFACE
    "${LIBTORCH_ROOT}/include"
    "${LIBTORCH_ROOT}/include/torch/csrc/api/include"
    "${CPP_LIBS_ROOT}/Boost/include/boost-1_91")
if (GSV_WITH_CUDA)
    target_include_directories(gsv_torch SYSTEM INTERFACE "${CUDA_INCLUDE_DIR}")
endif ()
target_link_directories(gsv_torch INTERFACE
    "${LIBTORCH_ROOT}/lib"
    "${LIBTORCH_ROOT}/lib/mimalloc-2.5"
    "${CPP_LIBS_ROOT}/Boost/lib"
    "${OPENBLAS_ROOT}/lib"
    "${CUDA_LIB_DIR}"
    "${ONEMPI_LIB_DIR}")
target_link_libraries(gsv_torch INTERFACE
    torch.lib torch_cpu.lib c10.lib
    dnnl.lib kineto.lib libittnotify.lib libprotobuf.lib libprotobuf-lite.lib
    sleef.lib cpuinfo.lib openblas.lib onnx.lib onnx_proto.lib
    libiomp5md.lib advapi32.lib
    libboost_locale-vc145-mt-s-x64-1_91.lib
    delayimp.lib)
if (GSV_WITH_CUDA)
    target_link_libraries(gsv_torch INTERFACE
        torch_cuda.lib c10_cuda.lib
        cudart_static.lib cublas.lib cublasLt.lib cudnn.lib curand.lib
        cufft.lib cusparse.lib cusolver.lib nvrtc.lib cuda.lib)
else ()
    target_link_libraries(gsv_torch INTERFACE cudart_static.lib)
endif ()

# 静态 libtorch 对「最终可执行」的硬性要求：全量归档 + 大栈
set(GSV_TORCH_LINK_OPTIONS
    /STACK:16777216
    /WHOLEARCHIVE:torch.lib
    /WHOLEARCHIVE:torch_cpu.lib
    /WHOLEARCHIVE:c10.lib)
if (GSV_WITH_CUDA)
    list(APPEND GSV_TORCH_LINK_OPTIONS /WHOLEARCHIVE:torch_cuda.lib /WHOLEARCHIVE:c10_cuda.lib)
endif ()
target_link_options(gsv_torch INTERFACE ${GSV_TORCH_LINK_OPTIONS})
