# ============================================================================
# tvlib —— 文本生成音频（TTS / 声音克隆）静态库
# 原 cmake/modules.cmake、cmake/tvlibConfig.cmake.in、dit/dit.cmake 已合并到此；
# 仍支持作为 voc 子工程或单独 cmake -S 本目录构建（独立模式内联编译设置与本地桩）。
# ============================================================================
cmake_minimum_required(VERSION 4.5)

set(TVLIB_VERSION "1.0.0")

if (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(TVLIB_STANDALONE ON)
    # ---- 独立构建时的 MSVC 工具链设置（原 msvc.cmake）----
    set(CMAKE_MSVC_RUNTIME_LIBRARY MultiThreaded)
    set(CMAKE_CXX_STANDARD 23)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)
    if (NOT CMAKE_BUILD_TYPE AND NOT DEFINED ENV{CMAKE_BUILD_TYPE})
        set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
    endif ()
    function(voc_configure_msvc target)
        target_compile_options(${target} PRIVATE
            "$<$<COMPILE_LANGUAGE:CXX>:/utf-8;/permissive-;/Zc:preprocessor;/EHsc;/bigobj;/W3;/wd4267;/wd4244;/wd4305;/wd4309;/wd4005;/wd4068>")
        target_compile_definitions(${target} PRIVATE NOMINMAX _USE_MATH_DEFINES
            _CRT_SECURE_NO_WARNINGS
            _SILENCE_CXX23_DENORM_DEPRECATION_WARNING _SILENCE_ALL_CXX23_DEPRECATION_WARNINGS)
    endfunction()
    project(tvlib VERSION ${TVLIB_VERSION} LANGUAGES CXX)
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
# 独立构建沿用 SDK 的安装路径，嵌入主工程时保持宿主的应用安装前缀。
if (TVLIB_STANDALONE AND (CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT
        OR CMAKE_INSTALL_PREFIX STREQUAL "C:/Program Files (x86)/tvlib"))
    set(CMAKE_INSTALL_PREFIX "${CPP_LIBS_ROOT}/tvlib" CACHE PATH "tvlib SDK 安装前缀" FORCE)
endif ()
if (NOT DEFINED LIBTORCH_ROOT)
    set(LIBTORCH_ROOT "${CPP_LIBS_ROOT}/libtorch" CACHE PATH "LibTorch（/MT 静态）")
endif ()
if (NOT DEFINED ONEMPI_LIB_DIR)
    set(ONEMPI_LIB_DIR "C:/Program Files (x86)/Intel/oneAPI/compiler/latest/lib" CACHE PATH "Intel OpenMP 目录")
endif ()
set(OPENBLAS_ROOT "${CPP_LIBS_ROOT}/OpenBLAS-dynarch" CACHE PATH "OpenBLAS 根目录")

foreach (required IN ITEMS
        "${LIBTORCH_ROOT}/include/torch/csrc/api/include/torch/torch.h"
        "${LIBTORCH_ROOT}/lib/torch.lib"
        "${CPP_LIBS_ROOT}/sentencepiece/include/sentencepiece_processor.h"
        "${CPP_LIBS_ROOT}/sentencepiece/lib/sentencepiece.lib")
    if (NOT EXISTS "${required}")
        message(FATAL_ERROR "缺少依赖：${required}（用 -D<变量>=<路径> 覆盖默认值）")
    endif ()
endforeach ()

# ---- Torch 依赖归属 ----
if (TVLIB_STANDALONE)
    # ---- 第三方静态依赖：libtorch 全量归档 + 本地链接桩补 CUPTI / fmt / mimalloc 符号 ----
    add_library(tvlib_deps INTERFACE)
    target_include_directories(tvlib_deps SYSTEM INTERFACE
        "${LIBTORCH_ROOT}/include"
        "${LIBTORCH_ROOT}/include/torch/csrc/api/include"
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
    option(TVLIB_WITH_CUDA "独立构建 tvlib 时链接 LibTorch CUDA" OFF)
    if (TVLIB_WITH_CUDA)
        find_package(CUDAToolkit 13.3 REQUIRED)
        target_link_directories(tvlib_deps INTERFACE "${CUDAToolkit_LIBRARY_DIR}")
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
        # 独立构建不链 cudart_static，改由本地链接桩提供（VOC_STUB_CUDART）。
        set(TVLIB_STUB_CUDART ON)
    endif ()
else ()
    # 主构建的 LibTorch 头/库、链接参数与链接桩统一由 Torch 后端目标提供；
    # 这里只保留 LongCat 源码直接包含的第三方头（SentencePiece）。
    message(STATUS "tvlib: 复用 Torch 后端公共目标（voc_torch_script / voc_torch_cpu_link）")
    add_library(tvlib_deps INTERFACE)
    target_include_directories(tvlib_deps SYSTEM INTERFACE
        "${CPP_LIBS_ROOT}/sentencepiece/include")
endif ()

# ---- 库本体（静态库：/MT，Release）----
add_library(tvlib STATIC
    src/tts.cpp
    src/engine.cpp
    src/detail/audio_io.cpp
    src/detail/synthesis.cpp
    src/detail/text_norm.cpp
    src/detail/text_split.cpp
    src/detail/text_plan.cpp
    src/model/model.cpp
    src/model/sampling.cpp
    src/support/fsutil.cpp
    src/support/text.cpp)
voc_configure_msvc(tvlib)
add_library(tvlib::tvlib ALIAS tvlib)

# ---- 接口模块（原 cmake/modules.cmake）----
if (TARGET tvlib_modules)
    return()
endif ()
add_library(tvlib_modules STATIC)
voc_configure_msvc(tvlib_modules)
target_sources(tvlib_modules PUBLIC FILE_SET CXX_MODULES BASE_DIRS "${CMAKE_CURRENT_LIST_DIR}" FILES
    "${CMAKE_CURRENT_LIST_DIR}/tvlib.ixx")
target_compile_features(tvlib_modules PUBLIC cxx_std_23)
target_compile_options(tvlib_modules INTERFACE "$<INSTALL_INTERFACE:/utf-8>")

add_library(tvlib_detail_modules OBJECT)
voc_configure_msvc(tvlib_detail_modules)
target_sources(tvlib_detail_modules PUBLIC FILE_SET CXX_MODULES BASE_DIRS src FILES
    src/detail/detail_api.ixx
    src/support/support_api.ixx)
if (TVLIB_STANDALONE)
    target_link_libraries(tvlib_detail_modules PUBLIC tvlib_modules PRIVATE tvlib_deps)
else ()
    # 主构建不复制 LibTorch 依赖表：头路径来自后端导出的 voc_torch。
    target_link_libraries(tvlib_detail_modules PUBLIC tvlib_modules PRIVATE tvlib_deps voc_torch)
endif ()

# ---- AOTI 静态模型（原 dit/dit.cmake）----
set(DIT_DIR "${CMAKE_CURRENT_LIST_DIR}/dit")
set(TVLIB_AOTI_STATIC_DIR "${DIT_DIR}/aoti_static")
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
    "${DIT_DIR}/aoti_static_runner.cpp"
    "${DIT_DIR}/dit.cpp"
    PRIVATE FILE_SET CXX_MODULES BASE_DIRS "${DIT_DIR}" FILES
    "${DIT_DIR}/aoti_runner.ixx"
    "${DIT_DIR}/dit.ixx")
target_sources(tvlib_detail_modules PUBLIC FILE_SET CXX_MODULES BASE_DIRS "${DIT_DIR}"
    FILES "${TVLIB_AOTI_STATIC_DIR}/dit_lt256_dispatch.ixx")
set_source_files_properties("${TVLIB_AOTI_STATIC_DIR}/dit_lt256_kernel.cpp" PROPERTIES
    COMPILE_OPTIONS "/arch:AVX512;/DCPU_CAPABILITY_AVX512;/DCPU_CAPABILITY=AVX512;/openmp")
set_source_files_properties("${TVLIB_AOTI_STATIC_DIR}/dit_lt256_kernel_avx2.cpp" PROPERTIES
    COMPILE_OPTIONS "/arch:AVX2;/DCPU_CAPABILITY_AVX2;/DCPU_CAPABILITY=AVX2;/openmp")
set_source_files_properties("${TVLIB_AOTI_STATIC_DIR}/dit_lt256_wrapper.cpp" PROPERTIES
    COMPILE_OPTIONS "/openmp;/DUSE_MMAP_EXTERNAL")

# 独立 tvlib 构建没有 audio 子目录：内联原 wav.cmake 的守卫定义。
if (NOT TARGET voc_wav)
    add_library(voc_wav STATIC "${CMAKE_CURRENT_SOURCE_DIR}/../../../../audio/codec/wav.cpp")
    voc_configure_msvc(voc_wav)
    target_sources(voc_wav PUBLIC FILE_SET CXX_MODULES BASE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/../../../../audio/codec"
        FILES "${CMAKE_CURRENT_SOURCE_DIR}/../../../../audio/codec/wav.ixx")
endif ()

if (TVLIB_STANDALONE)
    # ---- 独立构建的本地 Torch 适配目标（仅 TVLIB_STANDALONE 可见）----
    set(tvlib_torch_source_dir "${CMAKE_CURRENT_SOURCE_DIR}/../../../../inference/backends/torch")
    add_library(tvlib_torch_script STATIC
        "${tvlib_torch_source_dir}/script.cpp"
        "${tvlib_torch_source_dir}/runtime.cpp")
    voc_configure_msvc(tvlib_torch_script)
    target_sources(tvlib_torch_script PUBLIC FILE_SET CXX_MODULES BASE_DIRS "${tvlib_torch_source_dir}" FILES
        "${tvlib_torch_source_dir}/runtime.ixx")
    target_link_libraries(tvlib_torch_script PRIVATE tvlib_deps)
    set_target_properties(tvlib_torch_script PROPERTIES EXPORT_NAME voc_torch_script)

    add_library(tvlib_torch_stubs OBJECT "${tvlib_torch_source_dir}/link_stubs.cpp")
    voc_configure_msvc(tvlib_torch_stubs)
    target_link_libraries(tvlib_torch_stubs PRIVATE tvlib_torch_script tvlib_deps)
    if (TVLIB_STUB_CUDART)
        target_compile_definitions(tvlib_torch_stubs PRIVATE VOC_STUB_CUDART=1)
    endif ()

    set(TVLIB_TORCH_SCRIPT_TARGET tvlib_torch_script)
    set(TVLIB_TORCH_LINK_SUPPORT tvlib_torch_stubs)
else ()
    # 主构建：script/runtime 与 CPU 链接桩都通过 Torch 后端导出的公共目标获得；
    # tvlib 不创建/修改 voc_torch_script，也不把后端 link_stubs.cpp 作为自身源编入。
    set(TVLIB_TORCH_SCRIPT_TARGET voc_torch_script)
    set(TVLIB_TORCH_LINK_SUPPORT voc_torch_cpu_link)
endif ()
target_link_libraries(tvlib PRIVATE
    voc_wav
    ${TVLIB_TORCH_SCRIPT_TARGET}
    $<BUILD_INTERFACE:${TVLIB_TORCH_LINK_SUPPORT}>)
target_link_libraries(tvlib PUBLIC $<BUILD_INTERFACE:tvlib_modules> PRIVATE $<BUILD_LOCAL_INTERFACE:tvlib_detail_modules>)
target_sources(tvlib PRIVATE FILE_SET CXX_MODULES BASE_DIRS src FILES
    src/detail/synthesis.ixx src/model/model.ixx)
foreach (component IN ITEMS text_encoder vae)
    target_sources(tvlib PRIVATE ${component}/${component}.cpp
        PRIVATE FILE_SET CXX_MODULES BASE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/${component}"
        FILES ${component}/${component}.ixx)
endforeach ()

target_link_libraries(tvlib PRIVATE tvlib_deps)
target_compile_definitions(tvlib PUBLIC UNICODE _UNICODE)

if (NOT DEFINED TVLIB_OUTPUT_DIR)
    set(TVLIB_OUTPUT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/out")
endif ()
set(TVLIB_OUT_LIB "${TVLIB_OUTPUT_DIR}/lib")
set(TVLIB_OUT_BIN "${TVLIB_OUTPUT_DIR}/bin")
set_target_properties(tvlib PROPERTIES
    ARCHIVE_OUTPUT_DIRECTORY "$<1:${TVLIB_OUT_LIB}>")

if (TVLIB_STANDALONE)
    set(TVLIB_LINK_OPTIONS_COMMON
        /STACK:16777216
        /WHOLEARCHIVE:torch.lib
        /WHOLEARCHIVE:torch_cpu.lib
        /WHOLEARCHIVE:c10.lib)
    if (TVLIB_WITH_CUDA)
        list(APPEND TVLIB_LINK_OPTIONS_COMMON /WHOLEARCHIVE:torch_cuda.lib /WHOLEARCHIVE:c10_cuda.lib)
    endif ()
    target_link_options(tvlib INTERFACE ${TVLIB_LINK_OPTIONS_COMMON})
endif ()

# ---- 示例 / 自检工具：单独构建默认打开，作为子工程默认关闭（voc 不需要第二个 270MB 的 exe）----
option(TVLIB_BUILD_TOOLS "构建 tv_demo（示例与自检工具）" ${TVLIB_STANDALONE})
if (TVLIB_BUILD_TOOLS)
    add_executable(tv_demo tools/tv_demo.cpp)
    voc_configure_msvc(tv_demo)
    target_include_directories(tv_demo PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(tv_demo PRIVATE tvlib tvlib_detail_modules tvlib_modules)
    target_compile_definitions(tv_demo PRIVATE UNICODE _UNICODE)
    set_target_properties(tv_demo PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "$<1:${TVLIB_OUT_BIN}>")
endif ()

# ---- 安装 / 导出：include + lib + cmake 包（供 find_package(tvlib)）----
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(tvlib_component COMPONENT TvlibSDK)
if (NOT TVLIB_STANDALONE)
    list(APPEND tvlib_component EXCLUDE_FROM_ALL)
    set(TVLIB_INSTALL_PREFIX "${CPP_LIBS_ROOT}/tvlib" CACHE PATH "tvlib SDK 安装目录")
    add_custom_target(tvlib_install
        COMMAND "${CMAKE_COMMAND}" --install "${PROJECT_BINARY_DIR}" --config "$<CONFIG>"
            --component TvlibSDK --prefix "${TVLIB_INSTALL_PREFIX}"
        DEPENDS tvlib
        COMMENT "Installing tvlib SDK in ${TVLIB_INSTALL_PREFIX}"
        VERBATIM)
    set_property(TARGET tvlib tvlib_install PROPERTY FOLDER "SDK")
endif ()

# The package entry point provides the public module directly to importers.
set_target_properties(tvlib_modules PROPERTIES EXPORT_NAME tvlib)
set_target_properties(tvlib PROPERTIES EXPORT_NAME engine)
target_link_libraries(tvlib_modules INTERFACE $<INSTALL_INTERFACE:tvlib::engine>)
install(TARGETS tvlib tvlib_deps
        EXPORT tvlibTargets ${tvlib_component}
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
install(TARGETS tvlib_modules voc_wav ${TVLIB_TORCH_SCRIPT_TARGET} EXPORT tvlibTargets ${tvlib_component}
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        FILE_SET CXX_MODULES DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/tvlib/modules")
install(EXPORT tvlibTargets
        NAMESPACE tvlib::
        CXX_MODULES_DIRECTORY cxx-modules
        FILE tvlibTargets.cmake
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/tvlib" ${tvlib_component})

# 原 cmake/tvlibConfig.cmake.in 模板改为配置期写入构建目录，仓库不再保留模板文件。
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/tvlibConfig.cmake.in"
    "@PACKAGE_INIT@\n\ninclude(\"\${CMAKE_CURRENT_LIST_DIR}/tvlibTargets.cmake\")\n\ncheck_required_components(tvlib)\n")
configure_package_config_file(
    "${CMAKE_CURRENT_BINARY_DIR}/tvlibConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/tvlibConfig.cmake"
    INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/tvlib")
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/tvlibConfigVersion.cmake"
    VERSION "${TVLIB_VERSION}"
    COMPATIBILITY SameMajorVersion)
install(FILES
        "${CMAKE_CURRENT_BINARY_DIR}/tvlibConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/tvlibConfigVersion.cmake"
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/tvlib" ${tvlib_component})

message(STATUS "tvlib ${TVLIB_VERSION} | /MT 静态库 → ${TVLIB_OUT_LIB}/tvlib.lib | standalone=${TVLIB_STANDALONE}")
