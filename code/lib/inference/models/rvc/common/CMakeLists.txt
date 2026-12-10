# ============================================================================
# rvc —— RVC 变声推理引擎（静态库 + rvc_cli + rvc_worker）
#
# 从 RVC WebUI 仓库的 rvc_cpp/ 合并而来：
#   - rvc      ：静态库（音频 DSP / .pth 读取 / net_g / HuBERT / RMVPE /
#                离线 pipeline / 实时引擎 / faiss 索引 / worker IPC 协议）
#   - rvc_cli  ：命令行转换工具（单文件/批量、--device cuda、--index）
#   - rvc_worker：VST 原生 worker（共享内存协议，与 RVCRealtimeVST 配套）
#
# 依赖复用 voc 顶层已定义的静态包（voc_torch / C:\Cpp_Libs），全部 /MT。
# 产物：<workspace>/out/bin/rvc_cli.exe、out/lib/rvc.lib
#
# 前置：本目录必须由 voc 顶层 CMakeLists 在 voc_torch 定义之后 add_subdirectory。
# ============================================================================
cmake_minimum_required(VERSION 3.28)

if (NOT TARGET voc_torch)
    message(FATAL_ERROR "lib/rvc 需要在 voc 顶层定义 voc_torch 之后再 add_subdirectory")
endif ()

set(RVC_OUT_BIN "${VOC_OUTPUT_ROOT}/bin")
set(RVC_OUT_LIB "${VOC_OUTPUT_ROOT}/lib")

set(RVC_COMPILE_OPTIONS
    /utf-8 /permissive- /Zc:preprocessor /EHsc /MP /W3 /bigobj
    /wd4267 /wd4244 /wd4305 /wd4309 /wd4005
    /DNOMINMAX /D_USE_MATH_DEFINES /D_CRT_SECURE_NO_WARNINGS
    /D_SILENCE_CXX23_DENORM_DEPRECATION_WARNING /D_SILENCE_ALL_CXX23_DEPRECATION_WARNINGS
    /DBOOST_ALL_NO_LIB /D_ITERATOR_DEBUG_LEVEL=0)

set(RVC_BOOST_JSON_LIB "${CPP_LIBS_ROOT}/Boost/lib/libboost_json-vc145-mt-s-x64-1_91.lib")
if (NOT EXISTS "${RVC_BOOST_JSON_LIB}")
    message(FATAL_ERROR "缺少 Boost.JSON：${RVC_BOOST_JSON_LIB}")
endif ()

function(rvc_apply_options target_name)
    target_compile_options(${target_name} PRIVATE ${RVC_COMPILE_OPTIONS})
    if (RVC_WITH_CUDA)
        target_compile_definitions(${target_name} PRIVATE RVC_WITH_CUDA=1)
    endif ()
    target_include_directories(${target_name}
        PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
        PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src" "${PROJECT_SOURCE_DIR}" "${PROJECT_SOURCE_DIR}/lib/training/conversion/rvc/common" "${CMAKE_CURRENT_SOURCE_DIR}/src/models")
    if (EXISTS "${CUDA_INCLUDE_DIR}")
        target_include_directories(${target_name} PRIVATE "${CUDA_INCLUDE_DIR}")
    endif ()
endfunction()

# ---- rvc 静态库 ----
file(GLOB_RECURSE RVC_LIB_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/core/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/io/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/models/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/pipeline/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/index/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/worker/ipc/*.cpp")
include(cmake/separation_sources.cmake)
add_library(rvc STATIC ${RVC_LIB_SOURCES}
    "${PROJECT_SOURCE_DIR}/lib/inference/models/hubert/hubert_base/hubert.cpp"
    "${PROJECT_SOURCE_DIR}/lib/inference/models/hubert/hubert_base/detail/hubert/config.cpp"
    "${PROJECT_SOURCE_DIR}/lib/inference/models/hubert/hubert_base/detail/hubert/weights.cpp"
    "${PROJECT_SOURCE_DIR}/lib/inference/models/rmvpe/rmvpe.cpp"
    "${PROJECT_SOURCE_DIR}/lib/inference/models/rmvpe/detail/rmvpe/e2e_model.cpp"
    "${PROJECT_SOURCE_DIR}/lib/inference/models/fcpe/fcpe.cpp"
    ${RVC_SEPARATION_SOURCES} ${RVC_LEGACY_SEPARATION_SOURCES})
set(RVC_PYMSS_LIBTORCH "" CACHE PATH "Native LibTorch 2.7.1/cu128 for source-matched PyMSS")
set(RVC_PYMSS_NOTICES "" CACHE PATH "LibTorch 2.7.1 LICENSE and NOTICE directory")
set(RVC_PYMSS_YAML_ROOT "C:/Cpp_Libs/md/Release/yaml-cpp" CACHE PATH "Dynamic-CRT yaml-cpp SDK for the native legacy Demucs runtime")
if(RVC_PYMSS_LIBTORCH)
    include(ExternalProject)
    ExternalProject_Add(rvc_pymss_runtime
        SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/tools/pymss_runtime"
        CMAKE_ARGS "-DRVC_PYMSS_LIBTORCH=${RVC_PYMSS_LIBTORCH}" "-DRVC_PYMSS_NOTICES=${RVC_PYMSS_NOTICES}"
                   "-DRVC_PYMSS_YAML_ROOT=${RVC_PYMSS_YAML_ROOT}"
                   "-DCMAKE_INSTALL_PREFIX=${RVC_OUT_BIN}/pymss-runtime"
        BUILD_ALWAYS TRUE)
    if(EXISTS "${RVC_PYMSS_YAML_ROOT}/lib/yaml-cpp.lib")
        set_property(SOURCE src/models/separation_model.cpp APPEND PROPERTY COMPILE_DEFINITIONS RVC_PYMSS_LEGACY_RUNTIME)
    endif()
    add_dependencies(rvc rvc_pymss_runtime)
    install(DIRECTORY "${RVC_OUT_BIN}/pymss-runtime/" DESTINATION pymss-runtime COMPONENT RvcRuntime EXCLUDE_FROM_ALL)
endif()
set(RVC_FFMPEG_ROOT "${GSV_ROOT}/out/deps/ffmpeg-8.1-lgpl" CACHE PATH
    "Native FFmpeg SDK for selectable PyMSS M4A encoders")
if(EXISTS "${RVC_FFMPEG_ROOT}/include/libavcodec/avcodec.h")
    add_library(rvc_m4a SHARED src/media/m4a.cpp)
    target_compile_options(rvc_m4a PRIVATE ${RVC_COMPILE_OPTIONS})
    target_include_directories(rvc_m4a PRIVATE "${RVC_FFMPEG_ROOT}/include")
    foreach(lib IN ITEMS avformat avcodec avutil swresample)
        target_link_libraries(rvc_m4a PRIVATE "${RVC_FFMPEG_ROOT}/lib/${lib}.lib")
    endforeach()
    foreach(config IN ITEMS RELEASE RELWITHDEBINFO DEBUG)
        set_target_properties(rvc_m4a PROPERTIES RUNTIME_OUTPUT_DIRECTORY_${config} "${RVC_OUT_BIN}/media")
    endforeach()
    foreach(dll IN ITEMS avformat-62 avcodec-62 avutil-60 swresample-6)
        configure_file("${RVC_FFMPEG_ROOT}/bin/${dll}.dll" "${RVC_OUT_BIN}/media/${dll}.dll" COPYONLY)
        install(FILES "${RVC_FFMPEG_ROOT}/bin/${dll}.dll" DESTINATION media COMPONENT RvcRuntime EXCLUDE_FROM_ALL)
    endforeach()
    configure_file("${RVC_FFMPEG_ROOT}/LICENSE.txt" "${RVC_OUT_BIN}/media/LICENSE.FFmpeg.txt" COPYONLY)
    install(FILES "${RVC_FFMPEG_ROOT}/LICENSE.txt" DESTINATION media RENAME LICENSE.FFmpeg.txt COMPONENT RvcRuntime EXCLUDE_FROM_ALL)
    install(TARGETS rvc_m4a RUNTIME DESTINATION media COMPONENT RvcRuntime EXCLUDE_FROM_ALL)
    add_dependencies(rvc rvc_m4a)
endif()
set(RVC_SOXR_ROOT "${CPP_LIBS_ROOT}/libsoxr" CACHE PATH
    "Static libsoxr SDK (/MT + Intel OpenMP) for PyMSS VR band resampling")
if(EXISTS "${RVC_SOXR_ROOT}/include/soxr.h" AND EXISTS "${RVC_SOXR_ROOT}/lib/soxr.lib")
    set_property(SOURCE "${PROJECT_SOURCE_DIR}/lib/inference/models/vr_separator/vr_separator.cpp" APPEND PROPERTY
        COMPILE_DEFINITIONS RVC_VR_SOXR RVC_VR_SOXR_STATIC)
    target_include_directories(rvc PRIVATE "${RVC_SOXR_ROOT}/include")
    target_link_libraries(rvc PRIVATE
        "${RVC_SOXR_ROOT}/lib/soxr.lib"
        "${RVC_SOXR_ROOT}/lib/libiomp5md.lib")
    # soxr.lib carries a /DEFAULTLIB:LIBOMP from MSVC's /openmp:llvm.  voc links
    # Intel libiomp5md explicitly; suppress the MSVC LLVM runtime so both the
    # RVC and GSV backends use the same Intel OpenMP runtime.
    target_link_options(rvc PUBLIC /NODEFAULTLIB:LIBOMP)
    message(STATUS "rvc: libsoxr 静态 /MT + Intel OpenMP 已启用（${RVC_SOXR_ROOT}）")
endif()
add_library(rvc::engine ALIAS rvc)
set(rvc_graph_dir "${CMAKE_CURRENT_SOURCE_DIR}/src/models/dml")
set(rvc_graph_generated "${CMAKE_CURRENT_BINARY_DIR}/generated")
add_custom_command(
    OUTPUT "${rvc_graph_generated}/net_graph.pb.cc" "${rvc_graph_generated}/net_graph.pb.h"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${rvc_graph_generated}"
    COMMAND "${LIBTORCH_ROOT}/bin/protoc.exe" "--cpp_out=${rvc_graph_generated}"
            "--proto_path=${rvc_graph_dir}" "${rvc_graph_dir}/net_graph.proto"
    DEPENDS "${rvc_graph_dir}/net_graph.proto"
    VERBATIM)
target_sources(rvc PRIVATE "${rvc_graph_generated}/net_graph.pb.cc")
set_source_files_properties("${rvc_graph_dir}/decoder_graph.cpp" "${rvc_graph_dir}/roformer_kernels.cpp"
    "${rvc_graph_dir}/torchgate_graph.cpp" PROPERTIES
    INCLUDE_DIRECTORIES "${rvc_graph_generated}")
rvc_apply_options(rvc)
# ONNX Runtime 1.20.x 头文件来自 C:\Cpp_Libs（运行期 LoadLibrary，不链 onnxruntime.lib）
target_include_directories(rvc PRIVATE "${CPP_LIBS_ROOT}/onnxruntime/include")
include("${PROJECT_SOURCE_DIR}/lib/inference/backends/onnxruntime/cpu.cmake")
target_link_libraries(rvc PUBLIC voc_torch)
target_link_libraries(rvc PRIVATE voc_onnxruntime_cpu "${RVC_BOOST_JSON_LIB}")
target_compile_definitions(rvc PUBLIC RVC_VERSION_STRING="0.1.0")
set_target_properties(rvc PROPERTIES
    ARCHIVE_OUTPUT_DIRECTORY                "${RVC_OUT_LIB}"
    ARCHIVE_OUTPUT_DIRECTORY_RELEASE        "${RVC_OUT_LIB}"
    ARCHIVE_OUTPUT_DIRECTORY_RELWITHDEBINFO "${RVC_OUT_LIB}")

# ---- 可执行文件共用的链接设置 ----
function(rvc_apply_executable_link target_name)
    target_sources(${target_name} PRIVATE
        "${PROJECT_SOURCE_DIR}/lib/inference/models/longcat/longcat_3.5b/src/detail/link_stubs.cpp")
    target_link_libraries(${target_name} PRIVATE rvc "${RVC_BOOST_JSON_LIB}")
    target_link_options(${target_name} PRIVATE
        /STACK:16777216
        /WHOLEARCHIVE:torch.lib
        /WHOLEARCHIVE:torch_cpu.lib
        /WHOLEARCHIVE:c10.lib)
    if (RVC_WITH_CUDA)
        target_link_options(${target_name} PRIVATE /WHOLEARCHIVE:torch_cuda.lib /WHOLEARCHIVE:c10_cuda.lib)
        target_link_libraries(${target_name} PRIVATE cudart_static.lib)
    else ()
        # CPU 构建：kineto 的 6 个 cudart 符号由 link_stubs.cpp 打桩，不依赖 CUDA Toolkit
        target_compile_definitions(${target_name} PRIVATE VOC_STUB_CUDART=1)
    endif ()
    set_target_properties(${target_name} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY                "${RVC_OUT_BIN}"
        RUNTIME_OUTPUT_DIRECTORY_RELEASE        "${RVC_OUT_BIN}"
        RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${RVC_OUT_BIN}")
endfunction()

# ---- 独立工具（rvc_cli / rvc_api / rvc_worker）：产品只交付 voc.exe，默认都不构建 ----
option(RVC_BUILD_CLI "构建 rvc_cli.exe（RVC 命令行工具）" OFF)
option(RVC_BUILD_WORKER "构建 rvc_worker.exe（RVCRealtimeVST 原生 worker）" OFF)
option(RVC_BUILD_API "构建 rvc_api.exe（RVC 原生 HTTP API）" OFF)

# PyMSS 音源分离的 yaml-cpp 支持属于 rvc 引擎本身（GUI 音源分离也用），与工具开关无关。
set(RVC_YAML_ROOT "${CPP_LIBS_ROOT}/../../dll/Release/paddle_inference/third_party/install/yaml-cpp"
    CACHE PATH "yaml-cpp SDK for PyMSS workflows")
if (EXISTS "${RVC_YAML_ROOT}/lib/yaml-cpp.lib" AND EXISTS "${RVC_YAML_ROOT}/include/yaml-cpp/yaml.h")
    set_property(SOURCE src/models/separation_model.cpp "${PROJECT_SOURCE_DIR}/lib/inference/models/roformer/common/roformer.cpp" APPEND PROPERTY COMPILE_DEFINITIONS RVC_HAVE_DEMUCS_YAML YAML_CPP_STATIC_DEFINE)
    set_property(SOURCE src/models/separation_model.cpp "${PROJECT_SOURCE_DIR}/lib/inference/models/roformer/common/roformer.cpp" APPEND PROPERTY INCLUDE_DIRECTORIES "${RVC_YAML_ROOT}/include")
    target_link_libraries(rvc PRIVATE "${RVC_YAML_ROOT}/lib/yaml-cpp.lib")
    set(RVC_HAVE_YAML TRUE)
endif ()

if (RVC_BUILD_CLI)
    add_executable(rvc_cli "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/main.cpp"
                           "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/model_package.cpp"
                           "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/pymss.cpp"
                           "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/pymss_download.cpp"
                           "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/pymss_server.cpp"
                           "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/pymss_workflow.cpp"
                           "${PROJECT_SOURCE_DIR}/lib/workflows/assets/models/asr_download.cpp"
                           "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/pymss_ensemble.cpp"
                           "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/separate.cpp")
    rvc_apply_options(rvc_cli)
    rvc_apply_executable_link(rvc_cli)
if(WIN32)
    set(RVC_TORCH_THIRD_PARTY "${CPP_LIBS_ROOT}/../../../src/pytorch/third_party" CACHE PATH "LibTorch third-party headers (cpp-httplib and miniz)")
    if(EXISTS "${RVC_TORCH_THIRD_PARTY}/miniz-3.0.2/miniz.h")
        set_property(SOURCE src/cli/model_package.cpp APPEND PROPERTY COMPILE_DEFINITIONS RVC_CLI_MINIZ)
        set_property(SOURCE src/cli/model_package.cpp APPEND PROPERTY INCLUDE_DIRECTORIES "${RVC_TORCH_THIRD_PARTY}/miniz-3.0.2")
    endif()
    if(EXISTS "${RVC_TORCH_THIRD_PARTY}/cpp-httplib/httplib.h" AND EXISTS "${RVC_TORCH_THIRD_PARTY}/miniz-3.0.2/miniz.h")
        target_compile_definitions(rvc_cli PRIVATE RVC_PYMSS_HTTP)
        target_include_directories(rvc_cli SYSTEM PRIVATE "${RVC_TORCH_THIRD_PARTY}/cpp-httplib" "${RVC_TORCH_THIRD_PARTY}/miniz-3.0.2")
        target_link_libraries(rvc_cli PRIVATE crypt32 ws2_32)
    endif()
    target_include_directories(rvc_cli PRIVATE "${PROJECT_SOURCE_DIR}")
    target_link_libraries(rvc_cli PRIVATE shell32 winhttp bcrypt)
    if (RVC_HAVE_YAML)
        target_compile_definitions(rvc_cli PRIVATE RVC_HAVE_WORKFLOW_YAML YAML_CPP_STATIC_DEFINE)
        target_include_directories(rvc_cli PRIVATE "${RVC_YAML_ROOT}/include")
        target_link_libraries(rvc_cli PRIVATE "${RVC_YAML_ROOT}/lib/yaml-cpp.lib")
    endif()
endif()
endif ()  # RVC_BUILD_CLI

# ---- rvc_worker：VST 原生 worker（可选）----
option(RVC_BUILD_WORKER "构建 rvc_worker.exe（RVCRealtimeVST 原生 worker）" OFF)
if (RVC_BUILD_WORKER)
    add_executable(rvc_worker "${CMAKE_CURRENT_SOURCE_DIR}/src/worker/main.cpp")
    rvc_apply_options(rvc_worker)
    rvc_apply_executable_link(rvc_worker)
endif ()

# ---- rvc_api：RVC 原生 HTTP API（官方 WebUI api_name 的可编程等价入口）----
# Boost.Beast/Asio 是 header-only（BOOST_ALL_NO_LIB 已定义），只需链接 ws2_32/mswsock；
# JSON 用 Boost.JSON（静态库由 rvc_apply_executable_link 一并链接）。
# 产物：<workspace>/out/bin/rvc_api.exe。默认端口 9890（gsv_api_v2 用 9880，互不冲突）。
option(RVC_BUILD_API "构建 rvc_api.exe（RVC 原生 HTTP API：Boost.Beast/Boost.JSON）" OFF)
if (RVC_BUILD_API)
    file(GLOB RVC_API_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/api/*.cpp")
    if (RVC_API_SOURCES)
        add_executable(rvc_api ${RVC_API_SOURCES})
        rvc_apply_options(rvc_api)
        rvc_apply_executable_link(rvc_api)
        target_link_libraries(rvc_api PRIVATE ws2_32 mswsock shell32)
        set_target_properties(rvc_api PROPERTIES CXX_SCAN_FOR_MODULES OFF)
        message(STATUS "rvc_api: RVC 原生 HTTP API → ${RVC_OUT_BIN}/rvc_api.exe")
    else ()
        message(STATUS "rvc_api: src/api 下没有 .cpp，跳过")
    endif ()
endif ()

# ---- 数值测试（默认关闭：需要 RVC 仓库生成的参考张量 rvc_cpp/out/ref）----
if(WIN32)
    set(rvc_programs "")
    foreach(program IN ITEMS rvc_cli rvc_worker rvc_api)
        if(TARGET ${program})
            list(APPEND rvc_programs ${program})
        endif()
    endforeach()
    if (rvc_programs)
        install(TARGETS ${rvc_programs} RUNTIME DESTINATION . COMPONENT RvcRuntime EXCLUDE_FROM_ALL)
    endif()
    set(pymss_resources "${PROJECT_SOURCE_DIR}/resources/rvc/pymss")
    install(FILES "${pymss_resources}/model_catalog.json" "${pymss_resources}/LICENSE.PyMSS.txt"
        DESTINATION pymss COMPONENT RvcRuntime EXCLUDE_FROM_ALL)
    get_filename_component(rvc_cuda_root "${CUDA_INCLUDE_DIR}" DIRECTORY)
    get_filename_component(rvc_linker_dir "${CMAKE_LINKER}" DIRECTORY)
    configure_file(install_runtime.cmake.in install_runtime.cmake @ONLY)
    install(SCRIPT "${CMAKE_CURRENT_BINARY_DIR}/install_runtime.cmake" COMPONENT RvcRuntime EXCLUDE_FROM_ALL)
endif()

option(RVC_BUILD_TESTS "构建 rvc 数值测试（需要 RVC 仓库参考张量）" OFF)
if (RVC_BUILD_TESTS)
    message(STATUS "rvc: 数值测试需要 RVC 仓库的参考张量与模型资产，请直接在 RVC 仓库用 rvc_cpp 工程运行；voc 内默认关闭。")
endif ()

message(STATUS "rvc: 引擎库 → ${RVC_OUT_LIB}/rvc.lib（rvc_cli/rvc_api/rvc_worker 默认不构建，产品只交付 voc.exe）")

# ============================================================================
# RVC C++ 训练链（rvc_train 静态库 + 开发期测试）
#   src/train：可训练 net_g、mel/f0 特征、数据集构建、训练循环
# ============================================================================
option(RVC_BUILD_TRAIN "构建 RVC C++ 训练链（rvc_train）" ON)
if (RVC_BUILD_TRAIN)
    file(GLOB_RECURSE RVC_TRAIN_SOURCES CONFIGURE_DEPENDS
        "${PROJECT_SOURCE_DIR}/lib/training/conversion/rvc/common/train/*.cpp")
    if (RVC_TRAIN_SOURCES)
        add_library(rvc_train STATIC ${RVC_TRAIN_SOURCES})
        rvc_apply_options(rvc_train)
        target_link_libraries(rvc_train PUBLIC rvc voc_torch)
        if (TARGET rvc_cli)
            target_link_libraries(rvc_cli PRIVATE rvc_train)
            target_compile_definitions(rvc_cli PRIVATE RVC_CLI_WITH_TRAIN)
        endif ()
        if (TARGET rvc_api)
            target_link_libraries(rvc_api PRIVATE rvc_train)
            target_compile_definitions(rvc_api PRIVATE RVC_API_WITH_TRAIN)
        endif ()
        set_target_properties(rvc_train PROPERTIES
            ARCHIVE_OUTPUT_DIRECTORY                "${RVC_OUT_LIB}"
            ARCHIVE_OUTPUT_DIRECTORY_RELEASE        "${RVC_OUT_LIB}"
            ARCHIVE_OUTPUT_DIRECTORY_RELWITHDEBINFO "${RVC_OUT_LIB}")
        message(STATUS "rvc_train: C++ 训练链库已启用 → ${RVC_OUT_LIB}/rvc_train.lib (${CMAKE_MATCH_COUNT})")
    else ()
        message(STATUS "rvc_train: 暂无 src/train 源文件（训练链未生成）")
    endif ()
endif ()

option(RVC_BUILD_DEV_TESTS "构建 lib/rvc 开发期测试（模型/对照数据需在 RVC 仓库）" OFF)
if (RVC_BUILD_DEV_TESTS)
    foreach(_t IN ITEMS audio hubert rmvpe netg index pipeline device cuda half cuda_graph realtime_gpu variants
            rank_sync dml_audio pymss_precision checkpoint_writer train_features train_dataset train_multispeaker
            train_smoke train_resume train_netg train_discriminators train_posterior train_netg_decomp
            norm_pcm16 pm fcpe protocol realtime realtime_pm worker audio_decode)
        if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/test_${_t}.cpp")
            add_executable(rvc_test_${_t} "${CMAKE_CURRENT_SOURCE_DIR}/test/test_${_t}.cpp")
            rvc_apply_options(rvc_test_${_t})
            rvc_apply_executable_link(rvc_test_${_t})
            if (TARGET rvc_train)
                target_link_libraries(rvc_test_${_t} PRIVATE rvc_train)
            endif ()
            target_include_directories(rvc_test_${_t} PRIVATE
                "${CMAKE_CURRENT_SOURCE_DIR}/test"
                "${CMAKE_CURRENT_SOURCE_DIR}/src")
            set_target_properties(rvc_test_${_t} PROPERTIES
                RUNTIME_OUTPUT_DIRECTORY                "${RVC_OUT_BIN}"
                RUNTIME_OUTPUT_DIRECTORY_RELEASE        "${RVC_OUT_BIN}"
                RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${RVC_OUT_BIN}")
            message(STATUS "rvc_train: 开发测试 rvc_test_${_t}")
        endif ()
    endforeach ()
endif ()

# index 写入器测试（只依赖 rvc 库）
if (RVC_BUILD_DEV_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/test_index_writer.cpp")
    add_executable(rvc_test_index_writer "${CMAKE_CURRENT_SOURCE_DIR}/test/test_index_writer.cpp")
    rvc_apply_options(rvc_test_index_writer)
    rvc_apply_executable_link(rvc_test_index_writer)
    target_include_directories(rvc_test_index_writer PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/test")
    set_target_properties(rvc_test_index_writer PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY                "${RVC_OUT_BIN}"
        RUNTIME_OUTPUT_DIRECTORY_RELEASE        "${RVC_OUT_BIN}"
        RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${RVC_OUT_BIN}")
    message(STATUS "rvc_train: 开发测试 rvc_test_index_writer")
endif ()
