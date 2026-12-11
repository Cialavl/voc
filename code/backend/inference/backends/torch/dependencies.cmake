set(LIBTORCH_ROOT  "${CPP_LIBS_ROOT}/libtorch" CACHE PATH "LibTorch（/MT 静态）")
set(ONEMPI_LIB_DIR "C:/Program Files (x86)/Intel/oneAPI/compiler/latest/lib" CACHE PATH "Intel OpenMP 目录")

# OpenBLAS：优先使用多架构（DYNAMIC_ARCH=1）构建，缺失时回退旧的单架构包。
# 多架构包内置 Haswell/Zen（AVX2）与 SkylakeX/CooperLake（AVX512）等多套内核，
# 启动时按 CPU 能力自动选择，无 AVX512 的机器也能跑；单架构包只适合 AVX512 机器。
if (EXISTS "${CPP_LIBS_ROOT}/OpenBLAS-dynarch/lib")
    set(_OPENBLAS_DEFAULT "${CPP_LIBS_ROOT}/OpenBLAS-dynarch")
else ()
    set(_OPENBLAS_DEFAULT "${CPP_LIBS_ROOT}/OpenBLAS")
endif ()
set(OPENBLAS_ROOT "${_OPENBLAS_DEFAULT}" CACHE PATH "OpenBLAS 根目录（优先 DYNAMIC_ARCH 多架构包）")
message(STATUS "OpenBLAS: ${OPENBLAS_ROOT}")

foreach (required IN ITEMS
        "${LIBTORCH_ROOT}/include/torch/csrc/api/include/torch/torch.h"
        "${CPP_LIBS_ROOT}/sentencepiece/include/sentencepiece_processor.h")
    if (NOT EXISTS "${required}")
        message(FATAL_ERROR "缺少依赖：${required}（用 -D<变量>=<路径> 覆盖默认值）")
    endif ()
endforeach ()

# ---- LibTorch 静态链接（全量归档后由 link_stubs.cpp 补齐 CUPTI / fmt / mimalloc 符号）----
add_library(voc_torch INTERFACE)
target_include_directories(voc_torch SYSTEM INTERFACE
    "${LIBTORCH_ROOT}/include"
    "${LIBTORCH_ROOT}/include/torch/csrc/api/include"
    "${CPP_LIBS_ROOT}/Boost/include/boost-1_91"
    "${CPP_LIBS_ROOT}/sentencepiece/include")
target_link_directories(voc_torch INTERFACE
    "${LIBTORCH_ROOT}/lib"
    "${LIBTORCH_ROOT}/lib/mimalloc-2.5"
    "${CPP_LIBS_ROOT}/Boost/lib"
    "${OPENBLAS_ROOT}/lib"
    "${CPP_LIBS_ROOT}/sentencepiece/lib"
    "${ONEMPI_LIB_DIR}")
target_link_libraries(voc_torch INTERFACE
    torch.lib torch_cpu.lib c10.lib
    dnnl.lib kineto.lib libittnotify.lib libprotobuf.lib libprotobuf-lite.lib
    sleef.lib cpuinfo.lib openblas.lib onnx.lib onnx_proto.lib
    libiomp5md.lib advapi32.lib sentencepiece.lib
    libboost_locale-vc145-mt-s-x64-1_91.lib
    delayimp.lib)
if (VOC_TORCH_WITH_CUDA)
    target_link_directories(voc_torch INTERFACE "${CUDA_LIB_DIR}")
    target_link_libraries(voc_torch INTERFACE torch_cuda.lib c10_cuda.lib cublas.lib cublasLt.lib
        cudnn.lib curand.lib cufft.lib cusparse.lib cusolver.lib nvrtc.lib cuda.lib)
endif ()
target_link_options(voc_torch INTERFACE /IGNORE:4217)
