# 声匠桌面工作台
# 无参数启动 GUI。带子命令时使用同一个可执行文件运行 CLI。
# 推理 CPU 静态链接，GPU 运行时通过 DLL 加载。
#
# 2026-12-15：各模块原有独立 *.cmake 片段（msvc.cmake、gpu.cmake、interfaces.cmake、
# package.cmake 等）已合并回所属目录的 CMakeLists.txt；源码树只保留各模块 CMakeLists.txt
# 与 CMakePresets.json。本文件只做全局入口、子目录编排与部署用例登记。

cmake_minimum_required(VERSION 4.5)

# ---- MSVC 工具链与全局编译设置（原 msvc.cmake；须在 project() 前设置 /MT）----
set(CMAKE_MSVC_RUNTIME_LIBRARY MultiThreaded)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if (CMAKE_GENERATOR STREQUAL "Ninja Multi-Config")
    if (NOT DEFINED ENV{CMAKE_CONFIGURATION_TYPES})
        set(CMAKE_CONFIGURATION_TYPES "Release;RelWithDebInfo" CACHE STRING "Build configurations")
    endif ()
elseif (NOT CMAKE_BUILD_TYPE AND NOT DEFINED ENV{CMAKE_BUILD_TYPE})
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif ()

# All project targets importing a BMI use the same C++ compiler options.
function(voc_configure_msvc target)
    target_compile_options(${target} PRIVATE
        "$<$<COMPILE_LANGUAGE:CXX>:/utf-8;/permissive-;/Zc:preprocessor;/EHsc;/bigobj;/W3;/wd4267;/wd4244;/wd4305;/wd4309;/wd4005;/wd4068>")
    target_compile_definitions(${target} PRIVATE NOMINMAX _USE_MATH_DEFINES
        _CRT_SECURE_NO_WARNINGS
        _SILENCE_CXX23_DENORM_DEPRECATION_WARNING _SILENCE_ALL_CXX23_DEPRECATION_WARNINGS)
endfunction()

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

set(CPP_LIBS_ROOT  "C:/Cpp_Libs/mt/lib/Release" CACHE PATH "Cpp_Libs 预编译库根目录")
# 旧版主工程的默认前缀指向 tvlib SDK。迁移这两个旧默认值，保留其他自定义前缀。
get_filename_component(workspace "${PROJECT_SOURCE_DIR}/.." ABSOLUTE)
set(dist_dir "${workspace}/dist/voc")
if (CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT
        OR CMAKE_INSTALL_PREFIX STREQUAL "${CPP_LIBS_ROOT}/tvlib"
        OR CMAKE_INSTALL_PREFIX STREQUAL "C:/Program Files (x86)/voc")
    set(CMAKE_INSTALL_PREFIX "${dist_dir}" CACHE PATH "声匠应用安装目录" FORCE)
endif ()
set(default_output_root "${CMAKE_CURRENT_SOURCE_DIR}/../out")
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

# CUDA 工具包探测放在顶层：CUDA::* 导入目标对全部子目录可见（各模块的 CUDA 变体与 GPU 插件共用）。
find_package(CUDAToolkit 13.3 QUIET)

# CMake Tools 按 FOLDER 折叠内部目标，应用入口保留在首层。
set(CMAKE_FOLDER "内部库")
add_subdirectory(backend)
option(BUILD_TESTING "Register voc regression tests" ON)
option(VOC_BUILD_APP "Build the desktop executable; OFF builds backend libraries and console tests only" ON)
if (BUILD_TESTING)
    enable_testing()
endif ()
add_subdirectory(tests)
if (VOC_BUILD_APP)
    add_subdirectory(app)
    set_property(TARGET voc PROPERTY FOLDER)
endif ()

# Torch GPU 链接时独占应用和插件的链接阶段。其余目标各拿自己的锁，仍可同时链接。
if (TARGET voc_torch_gpu)
    set(link_peers ${voc_gpu_targets})
    list(REMOVE_ITEM link_peers voc_torch_gpu)
    if (VOC_BUILD_APP)
        list(APPEND link_peers voc)
    endif ()
    set(link_guard "${CMAKE_BINARY_DIR}/CMakeFiles/voc-link.cmake")
    file(CONFIGURE OUTPUT "${link_guard}" CONTENT [=[
cmake_minimum_required(VERSION 4.5)
# cmake -P voc-link.cmake -- <目标名> <原链接命令...>
set(locks "${CMAKE_ARGV4}")
if (locks STREQUAL "voc_torch_gpu")
    set(locks "@link_peers@")
endif ()
foreach (peer IN LISTS locks)
    file(LOCK "${CMAKE_CURRENT_LIST_DIR}/${peer}.link.lock" GUARD PROCESS)
endforeach ()
math(EXPR last "${CMAKE_ARGC} - 1")
foreach (i RANGE 5 ${last})
    string(REPLACE ";" "\;" arg "${CMAKE_ARGV${i}}")
    list(APPEND command "${arg}")
endforeach ()
execute_process(COMMAND ${command} COMMAND_ERROR_IS_FATAL ANY)
]=] @ONLY)
    foreach (target IN ITEMS voc_torch_gpu ${link_peers})
        set_property(TARGET ${target} PROPERTY CXX_LINKER_LAUNCHER
            "${CMAKE_COMMAND}" -P "${link_guard}" -- "${target}")
    endforeach ()
endif ()

# 部署用例要调用 voc.exe，必须等 add_subdirectory(app) 创建 voc 目标之后登记（R09）。
# 放在 app 之后并保持 BUILD_TESTING/TARGET voc 守卫：VOC_BUILD_APP=OFF 时保持 0 个 deployment.*。
# 场景脚本与登记自检脚本正文在 tests/CMakeLists.txt 中维护，配置期写入构建目录。
if (BUILD_TESTING AND TARGET voc)
    set(deployment_check "${CMAKE_COMMAND}" "-Dexe=$<TARGET_FILE:voc>"
        "-Dsample=${VOC_TEST_AUDIO}" "-Dfunasr=${VOC_TEST_FUNASR}" "-Dct2=${VOC_TEST_CT2}" "-Dggml=${VOC_TEST_GGML}")
    set(scenarios workspace minimal ct2 ggml funasr)
    if (VOC_TEST_GUI)
        list(APPEND scenarios gui)
    endif ()
    foreach (scenario IN LISTS scenarios)
        add_test(NAME "deployment.${scenario}" COMMAND ${deployment_check} "-Dscenario=${scenario}"
            -P "${CMAKE_BINARY_DIR}/tests/deployment.cmake")
        set_tests_properties("deployment.${scenario}" PROPERTIES SKIP_REGULAR_EXPRESSION "SKIP: missing"
            TIMEOUT 600 RUN_SERIAL TRUE)
    endforeach ()
    list(LENGTH scenarios scenario_count)
    message(STATUS "deployment: 登记 ${scenario_count} 个部署场景：${scenarios}")
endif ()
