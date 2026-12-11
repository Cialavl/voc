# 声匠桌面工作台
# 无参数启动 GUI。带子命令时使用同一个可执行文件运行 CLI。
# 推理 CPU 静态链接，GPU 运行时通过 DLL 加载。

cmake_minimum_required(VERSION 4.5)

# 第三方静态包只提供 /MT 版本：Debug(/MTd) 会 CRT 冲突，因此只保留 /MT 配置
if (CMAKE_GENERATOR STREQUAL "Ninja Multi-Config")
    set(CMAKE_CONFIGURATION_TYPES "Release;RelWithDebInfo" CACHE STRING "Build configurations" FORCE)
endif ()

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
if (NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif ()
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")
option(VOC_GPU_BUILD_ONLY "仅配置 GPU 推理引擎及其依赖" OFF)

set(CPP_LIBS_ROOT  "C:/Cpp_Libs/mt/lib/Release" CACHE PATH "Cpp_Libs 预编译库根目录")
set(default_output_root "${CMAKE_CURRENT_SOURCE_DIR}/../out")
if (VOC_GPU_BUILD_ONLY)
    string(APPEND default_output_root "/gpu")
endif ()
set(VOC_OUTPUT_ROOT "${default_output_root}" CACHE PATH "Binary and library output root")
set(VOC_BIN_DIR "${VOC_OUTPUT_ROOT}/bin")

include(msvc.cmake)
include(backend/inference/backends/cuda.cmake)
include(backend/audio/codec/dependencies.cmake)
include(backend/inference/backends/torch/dependencies.cmake)
if (NOT VOC_GPU_BUILD_ONLY)
    include(backend/inference/models/longcat/longcat_3.5b/cmake/modules.cmake)
endif ()

add_subdirectory(backend)
if (NOT VOC_GPU_BUILD_ONLY)
    add_subdirectory(app)
    add_subdirectory(tests)
    set_property(DIRECTORY PROPERTY VS_STARTUP_PROJECT voc)
endif ()
