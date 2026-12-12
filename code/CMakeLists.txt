# 声匠桌面工作台
# 无参数启动 GUI。带子命令时使用同一个可执行文件运行 CLI。
# 推理 CPU 静态链接，GPU 运行时通过 DLL 加载。

cmake_minimum_required(VERSION 4.5)

include(msvc.cmake)
project(voc VERSION 1.1.0 LANGUAGES C CXX)

if (NOT MSVC)
    message(FATAL_ERROR "本项目只支持 MSVC（依赖 /MT 静态包与 Windows API）")
endif ()
if (NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(FATAL_ERROR "只支持 x64")
endif ()

if (NOT CMAKE_GENERATOR MATCHES "^Ninja")
    message(FATAL_ERROR "CMake 原生 import std 需要 Ninja。请在 x64 MSVC 开发者终端中使用 -G Ninja 配置。")
endif ()
option(VOC_GPU_BUILD_ONLY "仅配置 GPU 推理引擎及其依赖" OFF)

set(CPP_LIBS_ROOT  "C:/Cpp_Libs/mt/lib/Release" CACHE PATH "Cpp_Libs 预编译库根目录")
set(default_output_root "${CMAKE_CURRENT_SOURCE_DIR}/../out")
if (VOC_GPU_BUILD_ONLY)
    string(APPEND default_output_root "/gpu")
endif ()
set(VOC_OUTPUT_ROOT "${default_output_root}" CACHE PATH "Binary and library output root")
set(voc_config_subdir "")
string(TOLOWER "${CMAKE_BUILD_TYPE}" build_type)
if (CMAKE_CONFIGURATION_TYPES)
    set(voc_config_subdir "$<$<NOT:$<CONFIG:Release>>:/$<CONFIG>>")
elseif (NOT build_type STREQUAL "release")
    set(voc_config_subdir "/${CMAKE_BUILD_TYPE}")
endif ()
set(VOC_ARTIFACT_DIR "${VOC_OUTPUT_ROOT}${voc_config_subdir}")
set(VOC_BIN_DIR "${VOC_ARTIFACT_DIR}/bin")

include(backend/inference/backends/cuda.cmake)
include(backend/audio/codec/dependencies.cmake)
include(backend/inference/backends/torch/dependencies.cmake)
if (NOT VOC_GPU_BUILD_ONLY)
    include(backend/models/torch/longcat/longcat_3.5b/cmake/modules.cmake)
endif ()

add_subdirectory(backend)
if (NOT VOC_GPU_BUILD_ONLY)
    option(BUILD_TESTING "Register voc regression tests" ON)
    if (BUILD_TESTING)
        enable_testing()
    endif ()
    add_subdirectory(tests)
    add_subdirectory(app)
endif ()
