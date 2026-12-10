# 声匠桌面工作台
# 无参数启动 GUI。带子命令时使用同一个可执行文件运行 CLI。
# 推理 CPU 静态链接，GPU 运行时通过 DLL 加载。

cmake_minimum_required(VERSION 4.2)

# 第三方静态包只提供 /MT 版本：Debug(/MTd) 会 CRT 冲突，因此只保留 /MT 配置
set(CMAKE_CONFIGURATION_TYPES "Release;RelWithDebInfo" CACHE STRING "Build configurations" FORCE)

project(voc VERSION 1.1.0 LANGUAGES C CXX)

if (NOT MSVC)
    message(FATAL_ERROR "本项目只支持 MSVC（依赖 /MT 静态包与 Windows API）")
endif ()
if (NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(FATAL_ERROR "只支持 x64")
endif ()

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")
option(VOC_GPU_BUILD_ONLY "仅配置 GPU 推理引擎及其依赖" OFF)

include(cmake/dependencies/runtime.cmake)

# ---- RVC 变声引擎（lib/inference/models/rvc/common：静态库 + rvc_cli + rvc_worker；依赖上面的 voc_torch）----
option(VOC_BUILD_RVC "构建 RVC 变声引擎（lib/inference/models/rvc/common）" ON)
if (VOC_BUILD_RVC)
    add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/lib/inference/models/rvc/common" "${CMAKE_BINARY_DIR}/rvc")
endif ()

include(cmake/targets/foundation.cmake)

# ---- GSV 引擎源码（voc 本地集成；gsv_cpp 原工程不动）----
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/lib/inference/models/gsv/common" "${CMAKE_BINARY_DIR}/gsv")

include(cmake/targets/gpu_dispatch.cmake)

if (NOT VOC_GPU_BUILD_ONLY)
    include(cmake/targets/cpu_inference.cmake)
    include(cmake/targets/workflows.cmake)
    include(cmake/targets/application.cmake)
    include(cmake/targets/application_link.cmake)
    include(cmake/targets/bundle.cmake)
    set_property(DIRECTORY PROPERTY VS_STARTUP_PROJECT voc)
    source_group(TREE "${CMAKE_CURRENT_SOURCE_DIR}/app" FILES ${VOC_GUI_SOURCES})
    message(STATUS "voc: C++${CMAKE_CXX_STANDARD} | 产物 ${VOC_BIN_DIR}/voc.exe")

    add_executable(voc_runtime_checks EXCLUDE_FROM_ALL
        tests/integration/runtime_checks.cpp
        lib/inference/service/whisper/asr_cache.cpp)
    target_link_libraries(voc_runtime_checks PRIVATE voc_tasks voc_audio)
    target_compile_options(voc_runtime_checks PRIVATE /utf-8)
endif ()
