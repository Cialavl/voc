# ============================================================================
# tvlib —— 文本生成音频（TTS / 声音克隆）静态库
#
# 两种用法：
#   1) 作为 voc 的子工程：由 backend/inference/models/CMakeLists.txt 加载，
#      目标名 tvlib / tvlib::tvlib，与 GUI 共用同一套 /MT 依赖和 out/ 产物目录。
#   2) 单独构建：
#        cmake -S code/backend/inference/models/longcat/longcat_3.5b -B out/build/tvlib -G Ninja -DCMAKE_BUILD_TYPE=Release
#        cmake --build out/build/tvlib --config Release --target tvlib
#
# 安装（装的是能被 find_package 消费的包，默认不装，需要时显式执行）：
#   cmake --install <build-dir> --config Release --prefix <前缀>
#   -> <前缀>/lib/cmake/tvlib/modules/tvlib.ixx
#      <前缀>/lib/tvlib.lib
#      <前缀>/lib/cmake/tvlib/{tvlibConfig,tvlibConfigVersion,tvlibTargets}.cmake
#   外部工程：
#      find_package(tvlib CONFIG REQUIRED)
#      target_link_libraries(app PRIVATE tvlib::tvlib)   # 链接参数由库自己带
# ============================================================================
cmake_minimum_required(VERSION 4.5)

set(TVLIB_VERSION "1.0.0")

if (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(TVLIB_STANDALONE ON)
    # 第三方静态包只提供 /MT 版本：Debug(/MTd) 会 CRT 冲突，因此只保留 /MT 配置
    if (CMAKE_GENERATOR STREQUAL "Ninja Multi-Config")
        set(CMAKE_CONFIGURATION_TYPES "Release;RelWithDebInfo" CACHE STRING "Build configurations" FORCE)
    endif ()
    project(tvlib VERSION ${TVLIB_VERSION} LANGUAGES CXX)
    set(CMAKE_CXX_STANDARD 23)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")
    include("${CMAKE_CURRENT_SOURCE_DIR}/../../../../../msvc.cmake")
else ()
    # 子工程模式：C++ 标准、/MT、配置类型都沿用宿主（voc）的设置
    set(TVLIB_STANDALONE OFF)
endif ()

if (NOT MSVC)
    message(FATAL_ERROR "tvlib 只支持 MSVC（依赖 /MT 静态包与 Windows API）")
endif ()
if (NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(FATAL_ERROR "tvlib 只支持 x64")
endif ()

# ---- 依赖位置：宿主（voc）已定义就沿用，单独构建时给默认值 ----
if (NOT DEFINED CPP_LIBS_ROOT)
    set(CPP_LIBS_ROOT "C:/Cpp_Libs/mt/lib/Release" CACHE PATH "Cpp_Libs 预编译库根目录")
endif ()
if (NOT DEFINED LIBTORCH_ROOT)
    set(LIBTORCH_ROOT "${CPP_LIBS_ROOT}/libtorch" CACHE PATH "LibTorch（/MT 静态）")
endif ()
if (NOT DEFINED CUDA_LIB_DIR)
    set(CUDA_LIB_DIR "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.3/lib/x64" CACHE PATH "CUDA 静态库目录")
endif ()
if (NOT DEFINED ONEMPI_LIB_DIR)
    set(ONEMPI_LIB_DIR "C:/Program Files (x86)/Intel/oneAPI/compiler/latest/lib" CACHE PATH "Intel OpenMP 目录")
endif ()
if (NOT DEFINED OPENBLAS_ROOT)
    if (EXISTS "${CPP_LIBS_ROOT}/OpenBLAS-dynarch/lib")
        set(OPENBLAS_ROOT "${CPP_LIBS_ROOT}/OpenBLAS-dynarch" CACHE PATH "OpenBLAS 根目录（优先 DYNAMIC_ARCH 多架构包）")
    else ()
        set(OPENBLAS_ROOT "${CPP_LIBS_ROOT}/OpenBLAS" CACHE PATH "OpenBLAS 根目录")
    endif ()
endif ()

foreach (required IN ITEMS
        "${LIBTORCH_ROOT}/include/torch/csrc/api/include/torch/torch.h"
        "${LIBTORCH_ROOT}/lib/torch.lib"
        "${CPP_LIBS_ROOT}/sentencepiece/include/sentencepiece_processor.h"
        "${CPP_LIBS_ROOT}/sentencepiece/lib/sentencepiece.lib")
    if (NOT EXISTS "${required}")
        message(FATAL_ERROR "缺少依赖：${required}（用 -D<变量>=<路径> 覆盖默认值）")
    endif ()
endforeach ()

# ---- 第三方静态依赖：libtorch 全量归档 + link_stubs.cpp 补 CUPTI / fmt / mimalloc 符号 ----
add_library(tvlib_deps INTERFACE)
target_include_directories(tvlib_deps SYSTEM INTERFACE
    "${LIBTORCH_ROOT}/include"
    "${LIBTORCH_ROOT}/include/torch/csrc/api/include"
    "${CPP_LIBS_ROOT}/Boost/include/boost-1_91"
    "${CPP_LIBS_ROOT}/sentencepiece/include")
target_link_directories(tvlib_deps INTERFACE
    "${LIBTORCH_ROOT}/lib"
    "${LIBTORCH_ROOT}/lib/mimalloc-2.5"
    "${CPP_LIBS_ROOT}/Boost/lib"
    "${OPENBLAS_ROOT}/lib"
    "${CPP_LIBS_ROOT}/sentencepiece/lib"
    "${ONEMPI_LIB_DIR}")
# CPU 推理不需要链接 libtorch 的 CUDA 部分：关掉后 exe 启动不再依赖
# cudnn64_9 / cublas64_13 / cufft64_12 / cusparse64_12 / cusolver64_12 / nvrtc64_130_0 等 DLL。
option(TVLIB_WITH_CUDA "链接 libtorch CUDA 部分（voc CPU 推理不需要）" OFF)
if (TVLIB_WITH_CUDA)
    target_link_directories(tvlib_deps INTERFACE "${CUDA_LIB_DIR}")
    message(STATUS "tvlib: 链接 CUDA 部分（exe 启动需要 CUDA DLL）")
else ()
    message(STATUS "tvlib: CPU-only（kineto 使用内置 cudart 桩）")
endif ()

target_link_libraries(tvlib_deps INTERFACE
    torch.lib torch_cpu.lib c10.lib
    dnnl.lib kineto.lib libittnotify.lib libprotobuf.lib libprotobuf-lite.lib
    sleef.lib cpuinfo.lib openblas.lib onnx.lib onnx_proto.lib
    libiomp5md.lib advapi32.lib sentencepiece.lib
    libboost_locale-vc145-mt-s-x64-1_91.lib
    delayimp.lib)
if (TVLIB_WITH_CUDA)
    target_link_libraries(tvlib_deps INTERFACE
        torch_cuda.lib c10_cuda.lib
        cudart_static.lib cublas.lib cublasLt.lib cudnn.lib curand.lib
        cufft.lib cusparse.lib cusolver.lib nvrtc.lib cuda.lib)
else ()
    # kineto.lib（torch_cpu 的 profiler 部分）无条件引用 6 个 cudart 符号。
    # 这里不再链 cudart_static，改由 link_stubs.cpp 提供桩（VOC_STUB_CUDART）：
    # 构建机因此不需要安装 CUDA Toolkit；GPU 模块仍链真实 cudart_static。
    set(TVLIB_STUB_CUDART ON)
endif ()

# ---- 库本体（静态库：/MT，Release）----
add_library(tvlib STATIC
    src/tts.cpp
    src/engine.cpp
    src/runner.cpp
    src/detail/audio_io.cpp
    src/detail/synthesis.cpp
    src/detail/text_norm.cpp
    src/detail/text_split.cpp
    src/detail/text_plan.cpp
    src/model/model.cpp
    src/model/sampling.cpp
    ../../../backends/torch/link_stubs.cpp
    src/support/fsutil.cpp
    src/support/text.cpp)
add_library(tvlib::tvlib ALIAS tvlib)
include(cmake/modules.cmake)
add_library(tvlib_detail_modules OBJECT)
target_sources(tvlib_detail_modules PUBLIC FILE_SET CXX_MODULES BASE_DIRS src FILES
    src/detail/detail_api.ixx
    src/support/support_api.ixx)
target_link_libraries(tvlib_detail_modules PUBLIC tvlib_modules PRIVATE tvlib_deps)
include(dit/dit.cmake)
include("${CMAKE_CURRENT_SOURCE_DIR}/../../../../audio/codec/wav.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/../../../backends/torch/script.cmake")
if (TVLIB_STANDALONE)
    voc_add_torch_script(tvlib_deps)
else ()
    voc_add_torch_script(voc_torch)
endif ()
target_link_libraries(voc_torch_script PUBLIC $<INSTALL_INTERFACE:tvlib_deps>)
target_link_libraries(tvlib PRIVATE voc_wav voc_torch_script)
target_link_libraries(tvlib PUBLIC $<BUILD_INTERFACE:tvlib_modules> PRIVATE $<BUILD_LOCAL_INTERFACE:tvlib_detail_modules>)
target_sources(tvlib PRIVATE FILE_SET CXX_MODULES BASE_DIRS src FILES
    src/detail/synthesis.ixx src/model/model.ixx)
foreach (component IN ITEMS text_encoder vae)
    target_sources(tvlib PRIVATE ${component}/${component}.cpp
        PRIVATE FILE_SET CXX_MODULES BASE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/${component}"
        FILES ${component}/${component}.ixx)
endforeach ()

target_link_libraries(tvlib PUBLIC tvlib_deps)
if (TVLIB_STUB_CUDART)
    target_compile_definitions(tvlib PRIVATE VOC_STUB_CUDART=1)
endif ()
target_compile_definitions(tvlib PUBLIC UNICODE _UNICODE)

# 产物目录：宿主（voc）把库放到 <workspace>/out/lib，单独构建时放本目录 out/lib
if (NOT DEFINED TVLIB_OUTPUT_DIR)
    set(TVLIB_OUTPUT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/out")
endif ()
set(TVLIB_OUT_LIB "${TVLIB_OUTPUT_DIR}/lib")
set(TVLIB_OUT_BIN "${TVLIB_OUTPUT_DIR}/bin")
set_target_properties(tvlib PROPERTIES
    ARCHIVE_OUTPUT_DIRECTORY                "${TVLIB_OUT_LIB}"
    ARCHIVE_OUTPUT_DIRECTORY_RELEASE        "${TVLIB_OUT_LIB}"
    ARCHIVE_OUTPUT_DIRECTORY_RELWITHDEBINFO "${TVLIB_OUT_LIB}")

# 静态 libtorch 对「最终可执行」的硬性要求：全量归档 + 大栈。
# 挂在 tvlib 的 INTERFACE 上：消费方只要 target_link_libraries(app PRIVATE tvlib::tvlib)
# 就自动带上，不需要再记第二个目标。
set(TVLIB_LINK_OPTIONS_COMMON
    /STACK:16777216
    /WHOLEARCHIVE:torch.lib
    /WHOLEARCHIVE:torch_cpu.lib
    /WHOLEARCHIVE:c10.lib)
if (TVLIB_WITH_CUDA)
    list(APPEND TVLIB_LINK_OPTIONS_COMMON /WHOLEARCHIVE:torch_cuda.lib /WHOLEARCHIVE:c10_cuda.lib)
endif ()
target_link_options(tvlib INTERFACE ${TVLIB_LINK_OPTIONS_COMMON})

# ---- 示例 / 自检工具：单独构建默认打开，作为子工程默认关闭（voc 不需要第二个 270MB 的 exe）----
option(TVLIB_BUILD_TOOLS "构建 tv_demo（示例与自检工具）" ${TVLIB_STANDALONE})
if (TVLIB_BUILD_TOOLS)
    add_executable(tv_demo tools/tv_demo.cpp)
    target_include_directories(tv_demo PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(tv_demo PRIVATE tvlib tvlib_detail_modules tvlib_modules)
    target_compile_definitions(tv_demo PRIVATE UNICODE _UNICODE)
    set_target_properties(tv_demo PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY                "${TVLIB_OUT_BIN}"
        RUNTIME_OUTPUT_DIRECTORY_RELEASE        "${TVLIB_OUT_BIN}"
        RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${TVLIB_OUT_BIN}")
endif ()

# ---- 安装 / 导出：include + lib + cmake 包（供 find_package(tvlib)）----
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

# The package entry point provides the public module directly to importers.
set_target_properties(tvlib_modules PROPERTIES EXPORT_NAME tvlib)
set_target_properties(tvlib PROPERTIES EXPORT_NAME engine)
target_link_libraries(tvlib_modules INTERFACE $<INSTALL_INTERFACE:tvlib::engine>)
install(TARGETS tvlib tvlib_deps
        EXPORT tvlibTargets
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
install(TARGETS tvlib_modules voc_wav voc_torch_script EXPORT tvlibTargets
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        FILE_SET CXX_MODULES DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/tvlib/modules")
install(EXPORT tvlibTargets
        NAMESPACE tvlib::
        CXX_MODULES_DIRECTORY cxx-modules
        FILE tvlibTargets.cmake
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/tvlib")

configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/tvlibConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/tvlibConfig.cmake"
    INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/tvlib")
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/tvlibConfigVersion.cmake"
    VERSION "${TVLIB_VERSION}"
    COMPATIBILITY SameMajorVersion)
install(FILES
        "${CMAKE_CURRENT_BINARY_DIR}/tvlibConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/tvlibConfigVersion.cmake"
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/tvlib")

message(STATUS "tvlib ${TVLIB_VERSION} | /MT 静态库 → ${TVLIB_OUT_LIB}/tvlib.lib | standalone=${TVLIB_STANDALONE}")
