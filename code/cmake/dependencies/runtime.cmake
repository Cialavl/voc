# ---- 依赖位置（均可通过缓存变量覆盖）----
set(CPP_LIBS_ROOT  "C:/Cpp_Libs/mt/lib/Release" CACHE PATH "Cpp_Libs 预编译库根目录")
set(GLFW_SOURCE    "C:/Cpp_Libs/src/glfw-3.5.1" CACHE PATH "GLFW 源码目录")
set(LIBTORCH_ROOT  "${CPP_LIBS_ROOT}/libtorch" CACHE PATH "LibTorch（/MT 静态）")
set(MKUI_ROOT      "${CPP_LIBS_ROOT}/mkui" CACHE PATH "mkui（ImGui 桌面框架）")
set(CUDA_LIB_DIR   "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.3/lib/x64" CACHE PATH "CUDA 静态库目录")
set(CUDA_INCLUDE_DIR "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.3/include" CACHE PATH "CUDA 头文件目录（voc_gpu 模块用）")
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

# ---- tvlib：文本生成音频静态库（子工程，源码在 lib/inference/models/longcat/longcat_3.5b）----
# 与 GUI 共用同一套 /MT 依赖；产物统一落到 <workspace>/out/lib/tvlib.lib
set(default_output_root "${CMAKE_CURRENT_SOURCE_DIR}/../out")
if (VOC_GPU_BUILD_ONLY)
    string(APPEND default_output_root "/gpu")
endif ()
set(VOC_OUTPUT_ROOT "${default_output_root}" CACHE PATH "Binary and library output root")
set(VOC_BIN_DIR "${VOC_OUTPUT_ROOT}/bin")
if (NOT VOC_GPU_BUILD_ONLY)
    set(TVLIB_OUTPUT_DIR "${VOC_OUTPUT_ROOT}")
    set(TVLIB_BUILD_TOOLS OFF CACHE BOOL "构建 tvlib 的示例工具 tv_demo（voc 默认不需要）")
    add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/lib/inference/models/longcat/longcat_3.5b" "${CMAKE_BINARY_DIR}/tvlib")
endif ()

# ---- 编译选项（只作用于本工程的目标，不污染 GLFW 子工程）----
set(VOC_COMPILE_OPTIONS
    /utf-8 /permissive- /Zc:preprocessor /EHsc /MP4 /W3
    /DNOMINMAX /D_USE_MATH_DEFINES /D_CRT_SECURE_NO_WARNINGS
    /D_SILENCE_CXX23_DENORM_DEPRECATION_WARNING /D_SILENCE_ALL_CXX23_DEPRECATION_WARNINGS
    /DBOOST_ALL_NO_LIB)

# ---- GPT-SoVITS v5 引擎（源码已集成到 code/lib/inference/models/gsv/common）----
# gsv_cpp 原工程保持独立、不修改；voc 只使用其中被链接的四个静态库源码：
#   gsv_core / gsv_frontend / gsv_engine / gsv_checkpoint_io
# 第三方 Open JTalk / fastText 不复制进 voc，通过 VOC_GSV_DEPS_ROOT 指定源码目录。
get_filename_component(_GSV_ROOT_DEFAULT "${CMAKE_CURRENT_SOURCE_DIR}/../../voc/gsv_cpp" ABSOLUTE)
set(GSV_ROOT "${_GSV_ROOT_DEFAULT}" CACHE PATH "gsv_cpp 工程根（运行期模型兼容路径；源码不从这里编）")
set(VOC_GSV_DEPS_ROOT "" CACHE PATH "Open JTalk / fastText 第三方源码根（例如 <deps>/src）")
# ---- GLFW：优先源码构建；源码缺失时使用 C:\Cpp_Libs 的预编译包 ----
if (NOT VOC_GPU_BUILD_ONLY)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_DOCS     OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL        OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS   OFF CACHE BOOL "" FORCE)
if (EXISTS "${GLFW_SOURCE}/CMakeLists.txt")
    add_subdirectory("${GLFW_SOURCE}" "${CMAKE_BINARY_DIR}/glfw" EXCLUDE_FROM_ALL)
    if (WIN32)
        get_target_property(_glfw_sources glfw SOURCES)
        list(TRANSFORM _glfw_sources REPLACE "^(.*/)?win32_window\\.c$"
            "${CMAKE_CURRENT_SOURCE_DIR}/cmake/glfw_owned_window.c")
        set_property(TARGET glfw PROPERTY SOURCES "${_glfw_sources}")
        target_include_directories(glfw PRIVATE "${GLFW_SOURCE}/src")
    endif ()
else ()
    list(APPEND CMAKE_PREFIX_PATH "${CPP_LIBS_ROOT}/glfw")
    find_package(glfw3 CONFIG REQUIRED)
    set(GLFW_SOURCE "${CPP_LIBS_ROOT}/glfw")
    message(STATUS "GLFW: 使用预编译包 ${CPP_LIBS_ROOT}/glfw")
endif ()

# Build the same wg2 sources used to design and test the workstation.
get_filename_component(_desktop_mkui "${CMAKE_CURRENT_SOURCE_DIR}/../../imgui_mk" ABSOLUTE)
set(MKUI_SOURCE_DIR "${_desktop_mkui}" CACHE PATH "imgui_mk source checkout")
add_library(voc_mkui INTERFACE)
if(EXISTS "${MKUI_SOURCE_DIR}/imgui_mk/CMakeLists.txt")
    set(MKUI_GLFW_BUILT_FROM_SOURCE TRUE)
    foreach(part IN ITEMS glad imgui imgui_mk)
        add_subdirectory("${MKUI_SOURCE_DIR}/${part}" "${CMAKE_BINARY_DIR}/mkui/${part}" EXCLUDE_FROM_ALL)
        target_compile_options(${part} PRIVATE /utf-8 /Zc:preprocessor /DNOMINMAX /bigobj)
    endforeach()
    target_link_libraries(voc_mkui INTERFACE imgui_mk glfw)
else()
    find_package(mkui CONFIG REQUIRED PATHS "${MKUI_ROOT}" NO_DEFAULT_PATH)
    target_link_libraries(voc_mkui INTERFACE Mk::mkui)
endif()
endif ()

# AOTI/tvlib 与 torch_cpu 会重复导入同一批 aoti_torch_* 符号，这是设计如此。
if (MSVC)
    add_link_options(/IGNORE:4217)
endif ()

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
    "${CUDA_LIB_DIR}"
    "${ONEMPI_LIB_DIR}")
option(RVC_WITH_CUDA "Build native CUDA inference and training in RVC" OFF)

# 这些能力由对应引擎的 DLL 提供。RVC CUDA 能力使用 CUDA 版 rvc.lib。
option(VOC_BUILD_VOC_GPU          "构建 GGML CUDA DLL" OFF)
option(VOC_BUILD_GSV_GPU          "在 LibTorch CUDA DLL 中启用 GPT-SoVITS 合成与训练" OFF)
option(VOC_BUILD_RVC_GPU          "在 LibTorch CUDA DLL 中启用 RVC 离线变声" OFF)
option(VOC_BUILD_RVC_TRAIN_GPU    "在 LibTorch CUDA DLL 中启用 RVC 训练" OFF)
option(VOC_BUILD_RVC_REALTIME_GPU "在 LibTorch CUDA DLL 中启用 RVC 实时变声" OFF)
option(VOC_BUILD_VOC_CT2          "构建 CTranslate2 CUDA DLL" ON)
option(VOC_BUILD_ORT_GPU          "构建 ONNX Runtime DirectML DLL" OFF)

if (VOC_BUILD_RVC_GPU OR VOC_BUILD_RVC_TRAIN_GPU OR VOC_BUILD_RVC_REALTIME_GPU)
    set(RVC_WITH_CUDA ON)
endif ()

set(VOC_ANY_GPU_MODULE OFF)
if (VOC_BUILD_VOC_GPU OR VOC_BUILD_GSV_GPU OR VOC_BUILD_RVC_GPU OR VOC_BUILD_RVC_TRAIN_GPU OR VOC_BUILD_RVC_REALTIME_GPU)
    set(VOC_ANY_GPU_MODULE ON)
endif ()
if (VOC_ANY_GPU_MODULE AND NOT EXISTS "${CUDA_LIB_DIR}/cudart_static.lib")
    message(FATAL_ERROR "打开了 GPU 运行时模块，但 ${CUDA_LIB_DIR} 下没有 CUDA 库（需要 CUDA Toolkit 13.3）")
endif ()
target_link_libraries(voc_torch INTERFACE
    torch.lib torch_cpu.lib c10.lib
    dnnl.lib kineto.lib libittnotify.lib libprotobuf.lib libprotobuf-lite.lib
    sleef.lib cpuinfo.lib openblas.lib onnx.lib onnx_proto.lib
    libiomp5md.lib advapi32.lib sentencepiece.lib
    libboost_locale-vc145-mt-s-x64-1_91.lib
    delayimp.lib)
if (RVC_WITH_CUDA OR TVLIB_WITH_CUDA OR VOC_BUILD_GSV_GPU)
    target_link_libraries(voc_torch INTERFACE torch_cuda.lib c10_cuda.lib cublas.lib cublasLt.lib
        cudnn.lib curand.lib cufft.lib cusparse.lib cusolver.lib nvrtc.lib cuda.lib)
endif ()
