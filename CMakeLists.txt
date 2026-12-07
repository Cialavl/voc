# ============================================================================
# 声匠 · 音色克隆工作台 —— 单一 CMake 工程
#
#   GUI（mkui / ImGui）与推理引擎（LibTorch）编译成同一个 exe，
#   推理在进程内的工作线程上执行，没有 CLI、没有子进程。
#
#   文本生成音频的推理引擎抽成子工程 lib/tvlib（静态库 tvlib），GUI 通过 tvlib 的
#   公共接口调用；库可单独 install 成 cmake 包供其它工程 find_package(tvlib)。
#
#   依赖全部来自 C:\Cpp_Libs（include + lib 直接引用，无 conan 痕迹）：
#     mkui / glfw（源码）/ libtorch / Boost / sentencepiece / OpenBLAS / CUDA / oneAPI
#
#   构建：
#     cmake --preset release
#     cmake --build --preset release
#   产物：../out/bin/voc.exe
# ============================================================================
cmake_minimum_required(VERSION 3.28)

# 第三方静态包只提供 /MT 版本：Debug(/MTd) 会 CRT 冲突，因此只保留 /MT 配置
set(CMAKE_CONFIGURATION_TYPES "Release;RelWithDebInfo" CACHE STRING "Build configurations" FORCE)

project(voc VERSION 1.1.0 LANGUAGES CXX)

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
        "${MKUI_ROOT}/include/imgui_mk/mkui.h"
        "${LIBTORCH_ROOT}/include/torch/csrc/api/include/torch/torch.h"
        "${CPP_LIBS_ROOT}/sentencepiece/include/sentencepiece_processor.h")
    if (NOT EXISTS "${required}")
        message(FATAL_ERROR "缺少依赖：${required}（用 -D<变量>=<路径> 覆盖默认值）")
    endif ()
endforeach ()

# ---- tvlib：文本生成音频静态库（子工程，源码在 lib/tvlib）----
# 与 GUI 共用同一套 /MT 依赖；产物统一落到 <workspace>/out/lib/tvlib.lib
set(VOC_OUTPUT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../out" CACHE PATH "Binary and library output root")
set(TVLIB_OUTPUT_DIR "${VOC_OUTPUT_ROOT}")
set(TVLIB_BUILD_TOOLS OFF CACHE BOOL "构建 tvlib 的示例工具 tv_demo（voc 默认不需要）")
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/lib/tvlib" "${CMAKE_BINARY_DIR}/tvlib")

# ---- 编译选项（只作用于本工程的目标，不污染 GLFW 子工程）----
set(VOC_COMPILE_OPTIONS
    /utf-8 /permissive- /Zc:preprocessor /EHsc /MP /W3
    /DNOMINMAX /D_USE_MATH_DEFINES /D_CRT_SECURE_NO_WARNINGS
    /D_SILENCE_CXX23_DENORM_DEPRECATION_WARNING /D_SILENCE_ALL_CXX23_DEPRECATION_WARNINGS
    /DBOOST_ALL_NO_LIB)

# ---- GPT-SoVITS v5 引擎（源码已集成到 code/lib/gsv）----
# gsv_cpp 原工程保持独立、不修改；voc 只使用其中被链接的四个静态库源码：
#   gsv_core / gsv_frontend / gsv_engine / gsv_checkpoint_io
# 第三方 Open JTalk / fastText 不复制进 voc，通过 VOC_GSV_DEPS_ROOT 指定源码目录。
get_filename_component(_GSV_ROOT_DEFAULT "${CMAKE_CURRENT_SOURCE_DIR}/../gsv_cpp" ABSOLUTE)
set(GSV_ROOT "${_GSV_ROOT_DEFAULT}" CACHE PATH "gsv_cpp 工程根（运行期模型兼容路径；源码不从这里编）")
set(VOC_GSV_DEPS_ROOT "" CACHE PATH "Open JTalk / fastText 第三方源码根（例如 <deps>/src）")
# ---- GLFW：优先源码构建；源码缺失时使用 C:\Cpp_Libs 的预编译包 ----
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

# ---- mkui（界面框架静态包）----
add_library(voc_mkui INTERFACE)
target_include_directories(voc_mkui INTERFACE "${MKUI_ROOT}/include" "${GLFW_SOURCE}/include")
target_link_libraries(voc_mkui INTERFACE
    "${MKUI_ROOT}/lib/imgui_mk.lib"
    "${MKUI_ROOT}/lib/imgui.lib"
    "${MKUI_ROOT}/lib/glad.lib"
    glfw)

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
option(RVC_WITH_CUDA "Build native CUDA inference and training in RVC" ON)
target_link_libraries(voc_torch INTERFACE
    torch.lib torch_cpu.lib c10.lib
    dnnl.lib kineto.lib libittnotify.lib libprotobuf.lib libprotobuf-lite.lib
    sleef.lib cpuinfo.lib openblas.lib onnx.lib onnx_proto.lib
    libiomp5md.lib advapi32.lib sentencepiece.lib
    libboost_locale-vc145-mt-s-x64-1_91.lib
    cudart_static.lib delayimp.lib)
if (RVC_WITH_CUDA OR TVLIB_WITH_CUDA OR GSV_CUDA)
    target_link_libraries(voc_torch INTERFACE torch_cuda.lib c10_cuda.lib cublas.lib cublasLt.lib
        cudnn.lib curand.lib cufft.lib cusparse.lib cusolver.lib nvrtc.lib cuda.lib)
endif ()

# ---- RVC 变声引擎（lib/rvc：静态库 + rvc_cli + rvc_worker；依赖上面的 voc_torch）----
option(VOC_BUILD_RVC "构建 RVC 变声引擎（lib/rvc）" ON)
if (VOC_BUILD_RVC)
    add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/lib/rvc" "${CMAKE_BINARY_DIR}/rvc")
endif ()

# ---- GSV 引擎源码（voc 本地集成；gsv_cpp 原工程不动）----
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/lib/gsv" "${CMAKE_BINARY_DIR}/gsv")

# ---- 基础库：路径 / 文本 / 配置 / WAV（GUI 与工具共用）----
file(GLOB_RECURSE VOC_CORE_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/core/*.cpp")
add_library(voc_core STATIC ${VOC_CORE_SOURCES})
target_include_directories(voc_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CPP_LIBS_ROOT}/Boost/include/boost-1_91")
target_compile_options(voc_core PRIVATE ${VOC_COMPILE_OPTIONS})
target_compile_definitions(voc_core PUBLIC UNICODE _UNICODE)

# ---- 工具库：音色库生成（vocsp）----
file(GLOB_RECURSE VOCSP_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/tools/vocsp/*.cpp")
list(FILTER VOCSP_SOURCES EXCLUDE REGEX "whisper_cpu_stub\\.cpp$")

# ---- 可选：whisper.cpp ----
set(WHISPER_ROOT "${CPP_LIBS_ROOT}/whispercpp" CACHE PATH "whisper.cpp 静态包")
if (NOT EXISTS "${WHISPER_ROOT}/include/whisper.h" AND EXISTS "${CPP_LIBS_ROOT}/whispercpp-cpu/include/whisper.h")
    set(WHISPER_ROOT "${CPP_LIBS_ROOT}/whispercpp-cpu" CACHE PATH "whisper.cpp 静态包（CPU）" FORCE)
endif ()
option(VOC_WHISPER_CUDA "whisper.cpp 用 CUDA 后端（ON 会让 exe 启动依赖 CUDA DLL）" OFF)
set(_whisper_is_cuda_pkg FALSE)
if (EXISTS "${WHISPER_ROOT}/lib/ggml-cuda.lib")
    set(_whisper_is_cuda_pkg TRUE)
endif ()
add_library(voc_whisper INTERFACE)
target_include_directories(voc_whisper SYSTEM INTERFACE
    "${WHISPER_ROOT}/include"
    "${WHISPER_ROOT}/include/ggml")
target_link_libraries(voc_whisper INTERFACE
    "${WHISPER_ROOT}/lib/whisper.lib"
    "${WHISPER_ROOT}/lib/ggml.lib"
    "${WHISPER_ROOT}/lib/ggml-base.lib"
    "${WHISPER_ROOT}/lib/ggml-cpu.lib")
if (VOC_WHISPER_CUDA)
    target_link_libraries(voc_whisper INTERFACE
        "${WHISPER_ROOT}/lib/ggml-cuda.lib" cudart_static.lib cublas.lib cublasLt.lib cuda.lib)
endif ()

add_library(vocsp STATIC ${VOCSP_SOURCES})
target_link_libraries(vocsp PRIVATE winhttp bcrypt voc_whisper)
if (_whisper_is_cuda_pkg AND NOT VOC_WHISPER_CUDA)
    target_sources(vocsp PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/tools/vocsp/whisper_cpu_stub.cpp")
endif ()
target_include_directories(vocsp PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(vocsp PUBLIC voc_torch voc_core mfplat mfreadwrite mfuuid ole32 propsys
    libboost_json-vc145-mt-s-x64-1_91.lib)
if (TARGET rvc::engine)
    target_link_libraries(vocsp PRIVATE rvc::engine)
    target_compile_definitions(vocsp PRIVATE VOCSP_WITH_UNIASR)
endif()
target_compile_options(vocsp PRIVATE ${VOC_COMPILE_OPTIONS})
target_compile_definitions(vocsp PRIVATE UNICODE _UNICODE)

# 产物固定到工作区 out/bin（与 input/ audio_text/ exported_models/ 同级）
set(VOC_BIN_DIR "${VOC_OUTPUT_ROOT}/bin")

# ---- 独立的 CTranslate2 原生运行库 ----
# ---- CTranslate2：可选 ASR 后端 ----
# 默认优先把静态 CT2 链接进 voc.exe；没有静态 SDK 时回退到 voc_ct2.dll。
set(_VOC_CT2_STATIC_DEFAULT "")
if (EXISTS "${CPP_LIBS_ROOT}/ctranslate2-4.9.1-static-openblas/lib/ctranslate2.lib")
    set(_VOC_CT2_STATIC_DEFAULT ON)
endif ()
option(VOC_CT2_STATIC "Link CTranslate2 statically into voc.exe" ${_VOC_CT2_STATIC_DEFAULT})
set(VOC_CT2_STATIC_ROOT "${CPP_LIBS_ROOT}/ctranslate2-4.9.1-static-openblas" CACHE PATH
    "CTranslate2 static SDK (ctranslate2.lib + cpu_features.lib + headers)")
set(VOC_CT2_MKL_LIB_DIR "C:/Program Files (x86)/Intel/oneAPI/mkl/latest/lib" CACHE PATH "Intel oneMKL static lib directory")
set(VOC_CT2_IOMP_LIB "C:/Program Files (x86)/Intel/oneAPI/compiler/latest/lib/libiomp5md.lib" CACHE FILEPATH "Intel OpenMP import library")
set(VOC_CT2_RUNTIME_ROOT "${CPP_LIBS_ROOT}/ctranslate2-4.9.1" CACHE PATH
    "Shared CT2 SDK tree used for runtime CUDA/OpenMP DLLs")

set(_VOC_CT2_DEFAULT "")
if (EXISTS "${CPP_LIBS_ROOT}/ctranslate2-4.9.1/include/ctranslate2/models/whisper.h"
    AND EXISTS "${CPP_LIBS_ROOT}/ctranslate2-4.9.1/lib/ctranslate2.lib"
    AND EXISTS "${CPP_LIBS_ROOT}/ctranslate2-4.9.1/bin/ctranslate2.dll")
    set(_VOC_CT2_DEFAULT "${CPP_LIBS_ROOT}/ctranslate2-4.9.1")
endif ()
set(VOC_CT2_ROOT "${_VOC_CT2_DEFAULT}" CACHE PATH "CTranslate2 shared SDK (dynamic fallback)")

if (VOC_CT2_STATIC)
    if (NOT EXISTS "${VOC_CT2_STATIC_ROOT}/lib/ctranslate2.lib")
        message(FATAL_ERROR "VOC_CT2_STATIC=ON，但缺少 ${VOC_CT2_STATIC_ROOT}/lib/ctranslate2.lib")
    endif ()
    add_library(voc_ct2_bridge STATIC "${CMAKE_CURRENT_SOURCE_DIR}/src/gpu/voc_ct2.cpp")
    target_include_directories(voc_ct2_bridge PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${VOC_CT2_STATIC_ROOT}/include")
    target_compile_options(voc_ct2_bridge PRIVATE /utf-8 /permissive)
    target_compile_definitions(voc_ct2_bridge PUBLIC VOC_CT2_STATIC)
    set_target_properties(voc_ct2_bridge PROPERTIES
        MSVC_RUNTIME_LIBRARY "MultiThreaded"
        CXX_STANDARD 20
        CXX_SCAN_FOR_MODULES OFF)
    target_link_libraries(voc_ct2_bridge PUBLIC
        "${VOC_CT2_STATIC_ROOT}/lib/ctranslate2.lib"
        "${VOC_CT2_STATIC_ROOT}/lib/cpu_features.lib"
        "${VOC_CT2_IOMP_LIB}"
        "${OPENBLAS_ROOT}/lib/openblas.lib"
        "${CUDA_LIB_DIR}/cudart.lib"
        "${CUDA_LIB_DIR}/cublas.lib"
        "${CUDA_LIB_DIR}/cublasLt.lib"
        "${CUDA_LIB_DIR}/cudadevrt.lib")
    target_link_options(voc_ct2_bridge INTERFACE /NODEFAULTLIB:LIBOMP /NODEFAULTLIB:vcomp)
    if (TARGET vocsp)
        target_compile_definitions(vocsp PRIVATE VOC_CT2_STATIC)
    endif ()
    message(STATUS "voc_ct2: CTranslate2 静态链接进 voc.exe（${VOC_CT2_STATIC_ROOT}）")
elseif (VOC_CT2_ROOT)
    find_library(VOC_CT2_IMPORT NAMES ctranslate2 PATHS "${VOC_CT2_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)
    if (NOT EXISTS "${VOC_CT2_ROOT}/bin/ctranslate2.dll")
        message(FATAL_ERROR "VOC_CT2_ROOT must contain bin/ctranslate2.dll")
    endif()
    add_library(voc_ct2 SHARED "${CMAKE_CURRENT_SOURCE_DIR}/src/gpu/voc_ct2.cpp")
    target_include_directories(voc_ct2 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src" "${VOC_CT2_ROOT}/include")
    target_link_libraries(voc_ct2 PRIVATE "${VOC_CT2_IMPORT}")
    target_compile_options(voc_ct2 PRIVATE /utf-8 /permissive)
    set_target_properties(voc_ct2 PROPERTIES MSVC_RUNTIME_LIBRARY "MultiThreadedDLL" CXX_STANDARD 20 CXX_SCAN_FOR_MODULES OFF)
    set_target_properties(voc_ct2 PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${VOC_BIN_DIR}"
        RUNTIME_OUTPUT_DIRECTORY_RELEASE "${VOC_BIN_DIR}"
        RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${VOC_BIN_DIR}")
    add_custom_command(TARGET voc_ct2 POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${VOC_CT2_ROOT}/bin/ctranslate2.dll" "$<TARGET_FILE_DIR:voc_ct2>")
    foreach (ct2_dep IN ITEMS
            cublas64_13.dll cublasLt64_13.dll cudart64_13.dll
            nvrtc64_130_0.dll nvrtc-builtins64_133.dll libiomp5md.dll)
        if (EXISTS "${VOC_CT2_ROOT}/bin/${ct2_dep}")
            add_custom_command(TARGET voc_ct2 POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${VOC_CT2_ROOT}/bin/${ct2_dep}" "$<TARGET_FILE_DIR:voc_ct2>")
        endif ()
    endforeach ()
    if (EXISTS "${VOC_CT2_ROOT}/LICENSE")
        add_custom_command(TARGET voc_ct2 POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${VOC_CT2_ROOT}/LICENSE" "$<TARGET_FILE_DIR:voc_ct2>/LICENSE.CTranslate2.txt")
    endif()
    message(STATUS "voc_ct2: CTranslate2 动态模块（${VOC_CT2_ROOT}）")
endif ()

file(GLOB_RECURSE VOC_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp")
list(FILTER VOC_SOURCES EXCLUDE REGEX "/src/tools/")
list(FILTER VOC_SOURCES EXCLUDE REGEX "/src/core/")
list(FILTER VOC_SOURCES EXCLUDE REGEX "/src/gpu/")
add_executable(voc ${VOC_SOURCES})
target_sources(voc PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/tools/voc_tool_main.cpp")

if (TARGET voc_ct2)
    add_dependencies(voc voc_ct2)
endif ()
if (TARGET voc_ct2_bridge)
    target_link_libraries(voc PRIVATE voc_ct2_bridge)
endif ()
if (VOC_CT2_STATIC AND VOC_CT2_RUNTIME_ROOT)
    foreach (ct2_dep IN ITEMS
            cublas64_13.dll cublasLt64_13.dll cudart64_13.dll
            nvrtc64_130_0.dll nvrtc-builtins64_133.dll libiomp5md.dll)
        if (EXISTS "${VOC_CT2_RUNTIME_ROOT}/bin/${ct2_dep}")
            add_custom_command(TARGET voc POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${VOC_CT2_RUNTIME_ROOT}/bin/${ct2_dep}" "$<TARGET_FILE_DIR:voc>")
        endif ()
    endforeach ()
endif ()
set(RVC_FAQ_FILE "${CMAKE_CURRENT_SOURCE_DIR}/resources/rvc/faq.md")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${RVC_FAQ_FILE}")
file(READ "${RVC_FAQ_FILE}" RVC_FAQ_TEXT)
configure_file(cmake/rvc_faq.hpp.in generated/rvc_faq.hpp @ONLY)
set_property(SOURCE src/ui/pages_rvc.cpp APPEND PROPERTY INCLUDE_DIRECTORIES "${CMAKE_CURRENT_BINARY_DIR}/generated")
set(GSV_SNDFILE_ROOT "${GSV_ROOT}/out/deps/libsndfile-1.2.2-win64" CACHE PATH "Native libsndfile SDK for Ogg decoding")
if(IS_DIRECTORY "${GSV_ROOT}/out/bin/media")
    add_custom_command(TARGET voc POST_BUILD COMMAND "${CMAKE_COMMAND}" -E copy_directory_if_different
        "${GSV_ROOT}/out/bin/media" "$<TARGET_FILE_DIR:voc>/media")
endif()
if(EXISTS "${GSV_SNDFILE_ROOT}/bin/sndfile.dll")
    add_custom_command(TARGET voc POST_BUILD COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        "${GSV_SNDFILE_ROOT}/bin/sndfile.dll" "${GSV_SNDFILE_ROOT}/COPYING.libsndfile" "$<TARGET_FILE_DIR:voc>")
endif()
# gsv_gpu.dll 的动态加载封装（放在 src/gpu/ 但属于主 exe；/src/gpu/ 整体被排除，单独加入）
target_sources(voc PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/gpu/gsv_gpu_client.cpp")

# ---- 可选：RVC GPU 运行时模块（CPU 主程序 + rvc_gpu.dll）----
# 主 exe 永不链接 CUDA；设置选择 CUDA/自动时由 rvc_runner 动态 LoadLibrary("rvc_gpu.dll")。
option(VOC_BUILD_RVC_GPU_MODULE "构建 rvc_gpu.dll（RVC CUDA 运行时模块）" ON)
# ---- 可选：RVC 实时变声 GPU 运行时模块（rvc_realtime_gpu.dll）----
if (RVC_WITH_CUDA AND TARGET rvc::engine)
    add_library(rvc_realtime_gpu SHARED
        "${CMAKE_CURRENT_SOURCE_DIR}/src/audio/realtime_host.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/audio/wasapi_audio.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/audio/portaudio_audio.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/audio/rvc_realtime_gpu_module.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/lib/tvlib/src/detail/link_stubs.cpp")
    target_include_directories(rvc_realtime_gpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(rvc_realtime_gpu PRIVATE voc_torch voc_core rvc::engine
        ole32 uuid winmm avrt propsys)
    target_compile_options(rvc_realtime_gpu PRIVATE ${VOC_COMPILE_OPTIONS})
    target_compile_definitions(rvc_realtime_gpu PRIVATE UNICODE _UNICODE VOC_RVC_REALTIME_GPU_MODULE=1)
    target_link_options(rvc_realtime_gpu PRIVATE
        /WHOLEARCHIVE:torch.lib /WHOLEARCHIVE:torch_cpu.lib /WHOLEARCHIVE:c10.lib
        /WHOLEARCHIVE:torch_cuda.lib /WHOLEARCHIVE:c10_cuda.lib
        /STACK:16777216)
    set_target_properties(rvc_realtime_gpu PROPERTIES
        OUTPUT_NAME "rvc_realtime_gpu"
        PREFIX ""
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_SCAN_FOR_MODULES OFF
        MSVC_RUNTIME_LIBRARY "MultiThreaded"
        RUNTIME_OUTPUT_DIRECTORY "${VOC_BIN_DIR}"
        RUNTIME_OUTPUT_DIRECTORY_RELEASE "${VOC_BIN_DIR}"
        RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${VOC_BIN_DIR}")
    message(STATUS "rvc_realtime_gpu: RVC 实时变声 CUDA 运行时模块 → ${VOC_BIN_DIR}/rvc_realtime_gpu.dll")
    add_dependencies(voc rvc_realtime_gpu)
endif ()

# ---- 可选：RVC 训练 GPU 运行时模块（rvc_train_gpu.dll）----
if (RVC_WITH_CUDA AND RVC_BUILD_TRAIN AND TARGET rvc_train)
    add_library(rvc_train_gpu SHARED
        "${CMAKE_CURRENT_SOURCE_DIR}/src/rvc_train/rvc_train_runner.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/rvc_train/rvc_train_gpu_module.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/lib/tvlib/src/detail/link_stubs.cpp")
    target_include_directories(rvc_train_gpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(rvc_train_gpu PRIVATE voc_torch voc_core vocsp rvc_train
        "${CPP_LIBS_ROOT}/Boost/lib/libboost_json-vc145-mt-s-x64-1_91.lib"
        mfplat mfreadwrite mfuuid ole32 propsys winmm)
    target_compile_options(rvc_train_gpu PRIVATE ${VOC_COMPILE_OPTIONS})
    target_compile_definitions(rvc_train_gpu PRIVATE UNICODE _UNICODE VOC_RVC_TRAIN_GPU_MODULE=1)
    target_link_options(rvc_train_gpu PRIVATE
        /WHOLEARCHIVE:torch.lib /WHOLEARCHIVE:torch_cpu.lib /WHOLEARCHIVE:c10.lib
        /WHOLEARCHIVE:torch_cuda.lib /WHOLEARCHIVE:c10_cuda.lib
        /STACK:16777216)
    set_target_properties(rvc_train_gpu PROPERTIES
        OUTPUT_NAME "rvc_train_gpu"
        PREFIX ""
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_SCAN_FOR_MODULES OFF
        MSVC_RUNTIME_LIBRARY "MultiThreaded"
        RUNTIME_OUTPUT_DIRECTORY "${VOC_BIN_DIR}"
        RUNTIME_OUTPUT_DIRECTORY_RELEASE "${VOC_BIN_DIR}"
        RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${VOC_BIN_DIR}")
    message(STATUS "rvc_train_gpu: RVC 训练 CUDA 运行时模块 → ${VOC_BIN_DIR}/rvc_train_gpu.dll")
    add_dependencies(voc rvc_train_gpu)
endif ()

if (RVC_WITH_CUDA AND VOC_BUILD_RVC_GPU_MODULE AND TARGET rvc::engine)
    add_library(rvc_gpu SHARED
        "${CMAKE_CURRENT_SOURCE_DIR}/src/rvc/rvc_runner.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/rvc/rvc_gpu_module.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/lib/tvlib/src/detail/link_stubs.cpp")
    target_include_directories(rvc_gpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(rvc_gpu PRIVATE voc_torch voc_core rvc::engine
        mfplat mfreadwrite mfuuid ole32 propsys winmm)
    target_compile_options(rvc_gpu PRIVATE ${VOC_COMPILE_OPTIONS})
    target_compile_definitions(rvc_gpu PRIVATE UNICODE _UNICODE VOC_RVC_GPU_MODULE=1)
    if (RVC_WITH_CUDA)
        target_link_options(rvc_gpu PRIVATE
            /WHOLEARCHIVE:torch.lib /WHOLEARCHIVE:torch_cpu.lib /WHOLEARCHIVE:c10.lib
            /WHOLEARCHIVE:torch_cuda.lib /WHOLEARCHIVE:c10_cuda.lib
            /STACK:16777216)
    endif ()
    set_target_properties(rvc_gpu PROPERTIES
        OUTPUT_NAME "rvc_gpu"
        PREFIX ""
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_SCAN_FOR_MODULES OFF
        MSVC_RUNTIME_LIBRARY "MultiThreaded"
        RUNTIME_OUTPUT_DIRECTORY "${VOC_BIN_DIR}"
        RUNTIME_OUTPUT_DIRECTORY_RELEASE "${VOC_BIN_DIR}"
        RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${VOC_BIN_DIR}")
    message(STATUS "rvc_gpu: RVC CUDA 运行时模块 → ${VOC_BIN_DIR}/rvc_gpu.dll")
    add_dependencies(voc rvc_gpu)
endif ()

target_include_directories(voc PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(voc PRIVATE tvlib voc_torch voc_mkui voc_core vocsp
    gsv_engine gsv_core gsv_frontend gsv_checkpoint_io
    winmm ole32 shell32 shlwapi uuid comctl32 dwmapi)
if (GSV_CUDA)
    # gsv CUDA 构建的静态库里引用了 torch_cuda/c10_cuda：必须全量归档，否则注册表/内核缺失
    # （表现为 torch::cuda::is_available() 返回 false 或运行期 ops 找不到）。
    target_link_options(voc PRIVATE /WHOLEARCHIVE:torch_cuda.lib /WHOLEARCHIVE:c10_cuda.lib)
    target_compile_definitions(voc PRIVATE VOC_GSV_CUDA=1)
    message(STATUS "gsv_engine: CUDA 构建已启用（主 exe 静态链接 CUDA；这是开发构建，不是产品版本）")
else ()
    message(STATUS "gsv_engine: CPU 构建（主 exe 无 CUDA 依赖）")
endif ()
if (TARGET rvc::engine)
    target_link_libraries(voc PRIVATE rvc::engine)
else ()
    target_link_libraries(voc PRIVATE gsv_checkpoint_io)
endif ()
if (TARGET rvc_train)
    target_link_libraries(voc PRIVATE rvc_train)
endif ()
target_compile_options(voc PRIVATE ${VOC_COMPILE_OPTIONS})
target_compile_definitions(voc PRIVATE UNICODE _UNICODE)

# 桌面应用：隐藏控制台（入口仍是标准 main()，用 /ENTRY 指定 CRT 启动桩）
# 纯头文件 + .cpp，不用 C++ 模块，关掉 MSBuild 的模块依赖扫描省时间
set_target_properties(voc PROPERTIES WIN32_EXECUTABLE TRUE CXX_SCAN_FOR_MODULES OFF)
# /STACK 与 /WHOLEARCHIVE 由 tvlib 的 INTERFACE 链接选项提供（链接 tvlib 时一并带入）
target_link_options(voc PRIVATE
    /ENTRY:mainCRTStartup
    /GUARD:CF)

set_target_properties(voc PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY                "${VOC_BIN_DIR}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE        "${VOC_BIN_DIR}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${VOC_BIN_DIR}")

# ---- 可选 GPU 模块 voc_gpu.dll ----
# 主 exe 只链 CPU 依赖；有 GPU 的机器上运行时 LoadLibrary 这个模块做 CUDA 推理
# （当前 = whisper CUDA）。模块缺失/加载失败自动回退 CPU。
option(VOC_BUILD_GPU_MODULE "构建 voc_gpu.dll（CUDA whisper，运行时按需加载；主 exe 不链 CUDA）" OFF)
# 优先用多架构包（whispercpp-multi：sm_75/80/86/89/120 + PTX）；没有则退回旧的单架构包
if (EXISTS "${CPP_LIBS_ROOT}/whispercpp-multi/lib/ggml-cuda.lib")
    set(_voc_gpu_whisper_default "${CPP_LIBS_ROOT}/whispercpp-multi")
else ()
    set(_voc_gpu_whisper_default "${CPP_LIBS_ROOT}/whispercpp")
endif ()
set(VOC_GPU_WHISPER_ROOT "${_voc_gpu_whisper_default}" CACHE PATH "CUDA 版 whisper.cpp 包（voc_gpu.dll 用）")
if (VOC_BUILD_GPU_MODULE)
    if (NOT EXISTS "${VOC_GPU_WHISPER_ROOT}/lib/ggml-cuda.lib")
        message(FATAL_ERROR
            "VOC_BUILD_GPU_MODULE=ON，但 ${VOC_GPU_WHISPER_ROOT} 不是 CUDA 版 whisper 包"
            "（缺少 lib/ggml-cuda.lib）。用 -DVOC_GPU_WHISPER_ROOT=... 指定。")
    endif ()
    add_library(voc_gpu SHARED "${CMAKE_CURRENT_SOURCE_DIR}/src/gpu/voc_gpu_whisper.cpp")
    target_include_directories(voc_gpu PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${VOC_GPU_WHISPER_ROOT}/include"
        "${VOC_GPU_WHISPER_ROOT}/include/ggml"
        "${CUDA_INCLUDE_DIR}")
    target_link_directories(voc_gpu PRIVATE "${CUDA_LIB_DIR}" "${VOC_GPU_WHISPER_ROOT}/lib")
    target_link_libraries(voc_gpu PRIVATE
        whisper.lib ggml.lib ggml-base.lib ggml-cpu.lib ggml-cuda.lib
        cudart_static.lib cublas.lib cublasLt.lib cuda.lib)
    target_compile_options(voc_gpu PRIVATE ${VOC_COMPILE_OPTIONS})
    target_compile_definitions(voc_gpu PRIVATE UNICODE _UNICODE VOC_GPU_BUILD=1)
    set_target_properties(voc_gpu PROPERTIES
        PREFIX "" OUTPUT_NAME "voc_gpu"
        RUNTIME_OUTPUT_DIRECTORY                "${VOC_BIN_DIR}"
        RUNTIME_OUTPUT_DIRECTORY_RELEASE        "${VOC_BIN_DIR}"
        RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${VOC_BIN_DIR}")
    message(STATUS "voc_gpu: 可选 GPU 模块已启用（${VOC_GPU_WHISPER_ROOT}；运行时加载，主 exe 无 CUDA 依赖）")
else ()
    message(STATUS "voc_gpu: 未启用（需要 GPU 加速时 -DVOC_BUILD_GPU_MODULE=ON）")
endif ()



set_property(DIRECTORY PROPERTY VS_STARTUP_PROJECT voc)
source_group(TREE "${CMAKE_CURRENT_SOURCE_DIR}/src" FILES ${VOC_SOURCES})

message(STATUS "voc: C++${CMAKE_CXX_STANDARD} | 产物 ${VOC_BIN_DIR}/voc.exe")

