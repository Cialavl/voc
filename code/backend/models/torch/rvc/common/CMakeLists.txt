# ============================================================================
# rvc —— RVC 变声推理引擎（静态库）
#
# 从 RVC WebUI 仓库的 rvc_cpp/ 合并而来：
#   - rvc      ：静态库（音频 DSP / .pth 读取 / net_g / HuBERT / RMVPE /
#                离线 pipeline / 实时引擎 / faiss 索引）
#
# 依赖复用 voc 顶层已定义的静态包（voc_torch / C:\Cpp_Libs），全部 /MT。
# 产物：<workspace>/out/lib/rvc.lib
#
# 前置：本目录必须由 voc 顶层 CMakeLists 在 voc_torch 定义之后 add_subdirectory。
# ============================================================================
cmake_minimum_required(VERSION 4.5)

if (NOT TARGET voc_torch)
    message(FATAL_ERROR "backend/models/torch/rvc/common 需要在 voc 顶层定义 voc_torch 之后再 add_subdirectory")
endif ()

set(RVC_OUT_BIN "${VOC_BIN_DIR}")
set(RVC_OUT_LIB "${VOC_ARTIFACT_DIR}/lib")


set(RVC_BOOST_JSON_LIB "${CPP_LIBS_ROOT}/Boost/lib/libboost_json-vc145-mt-s-x64-1_91.lib")
if (NOT EXISTS "${RVC_BOOST_JSON_LIB}")
    message(FATAL_ERROR "缺少 Boost.JSON：${RVC_BOOST_JSON_LIB}")
endif ()

function(rvc_apply_options target_name)
    set(model_dir "${CMAKE_CURRENT_FUNCTION_LIST_DIR}")
    if (RVC_WITH_CUDA)
        target_compile_definitions(${target_name} PRIVATE RVC_WITH_CUDA=1)
    endif ()
    target_include_directories(${target_name}
        PUBLIC "${model_dir}/include"
        PRIVATE "${model_dir}/src" "${PROJECT_SOURCE_DIR}" "${model_dir}/src/models")
    if (EXISTS "${CUDA_INCLUDE_DIR}")
        target_include_directories(${target_name} PRIVATE "${CUDA_INCLUDE_DIR}")
    endif ()
endfunction()

set(ort_models "${PROJECT_SOURCE_DIR}/backend/models/onnxruntime")
set(rvc_graph_dir "${ort_models}/rvc")
include(cmake/components.cmake)

# ---- rvc 静态库 ----
set(RVC_LIB_SOURCES
    src/core/cuda_graph.cpp
    src/core/torchgate.cpp
    src/io/audio_encoder.cpp
    src/io/model_tools.cpp
    src/io/pymss_m4a.cpp
    src/io/reference_tensor.cpp
    src/models/detail/netg/generator.cpp
    src/models/detail/netg/text_encoder.cpp
    "${ort_models}/rvc/decoder_graph.cpp"
    "${ort_models}/rvc/checkpoint_synthesis.cpp"
    "${ort_models}/roformer/roformer_kernels.cpp"
    "${ort_models}/torchgate/torchgate_graph.cpp"
    src/models/separation_model.cpp
    src/models/synthesizer.cpp
    src/pipeline/offline.cpp
    src/pipeline/realtime.cpp
    src/pipeline/separation.cpp)
include(cmake/separation_sources.cmake)
add_library(rvc STATIC ${RVC_LIB_SOURCES}
    "${PROJECT_SOURCE_DIR}/backend/models/torch/fcpe/fcpe.cpp"
    ${RVC_SEPARATION_SOURCES} ${RVC_LEGACY_SEPARATION_SOURCES})
voc_configure_msvc(rvc)
if (TARGET voc_ffmpeg)
    add_library(rvc_m4a SHARED src/media/m4a.cpp)
    voc_configure_msvc(rvc_m4a)
    target_link_libraries(rvc_m4a PRIVATE rvc_modules voc_ffmpeg)
    set_target_properties(rvc_m4a PROPERTIES RUNTIME_OUTPUT_DIRECTORY "$<1:${RVC_OUT_BIN}/media>")
    add_dependencies(rvc rvc_m4a)
endif()
set(RVC_SOXR_ROOT "${CPP_LIBS_ROOT}/libsoxr" CACHE PATH
    "Static libsoxr SDK (/MT + Intel OpenMP) for PyMSS VR band resampling")
if(EXISTS "${RVC_SOXR_ROOT}/include/soxr.h" AND EXISTS "${RVC_SOXR_ROOT}/lib/soxr.lib")
    set_property(SOURCE "${PROJECT_SOURCE_DIR}/backend/models/torch/vr_separator/vr_separator.cpp" APPEND PROPERTY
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
set(rvc_graph_generated "${CMAKE_CURRENT_BINARY_DIR}/generated")
add_custom_command(
    OUTPUT "${rvc_graph_generated}/net_graph.pb.cc" "${rvc_graph_generated}/net_graph.pb.h"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${rvc_graph_generated}"
    COMMAND "${LIBTORCH_ROOT}/bin/protoc.exe" "--cpp_out=${rvc_graph_generated}"
            "--proto_path=${rvc_graph_dir}" "${rvc_graph_dir}/net_graph.proto"
    DEPENDS "${rvc_graph_dir}/net_graph.proto"
    VERBATIM)
target_sources(rvc PRIVATE "${rvc_graph_generated}/net_graph.pb.cc")
target_sources(rvc PRIVATE FILE_SET graph_api TYPE CXX_MODULES BASE_DIRS "${rvc_graph_dir}" FILES "${rvc_graph_dir}/native_graph.ixx")
set_source_files_properties("${rvc_graph_dir}/native_graph.ixx" PROPERTIES INCLUDE_DIRECTORIES "${rvc_graph_generated}" OBJECT_DEPENDS "${rvc_graph_generated}/net_graph.pb.h")
set_source_files_properties("${rvc_graph_dir}/decoder_graph.cpp" "${ort_models}/roformer/roformer_kernels.cpp"
    "${ort_models}/torchgate/torchgate_graph.cpp" PROPERTIES
    INCLUDE_DIRECTORIES "${rvc_graph_generated}")
rvc_apply_options(rvc)
# ONNX Runtime CPU 静态链接，DirectML 通过 GPU 插件执行。
target_include_directories(rvc PRIVATE "${CPP_LIBS_ROOT}/onnxruntime/include")
target_link_libraries(rvc PUBLIC voc_torch rvc_modules rvc_model_support rvc_model_weights rvc_checkpoint_io
    rvc_hubert rvc_rmvpe rvc_pitch rvc_directml rvc_index rvc_netg_ops)
target_link_libraries(rvc PRIVATE voc_audio voc_onnxruntime_cpu "${RVC_BOOST_JSON_LIB}")
target_compile_definitions(rvc PUBLIC RVC_VERSION_STRING="0.1.0")
set_target_properties(rvc PROPERTIES
    ARCHIVE_OUTPUT_DIRECTORY "$<1:${RVC_OUT_LIB}>")

# ---- 可执行文件共用的链接设置 ----
function(rvc_apply_executable_link target_name)
    target_sources(${target_name} PRIVATE
        "${PROJECT_SOURCE_DIR}/backend/inference/backends/torch/link_stubs.cpp")
    target_link_libraries(${target_name} PRIVATE rvc voc_torch_script "${RVC_BOOST_JSON_LIB}")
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
        RUNTIME_OUTPUT_DIRECTORY "$<1:${RVC_OUT_BIN}>")
endfunction()


# PyMSS 音源分离的 yaml-cpp 支持属于 rvc 引擎本身（GUI 音源分离也用），与工具开关无关。
set(RVC_YAML_ROOT "${CPP_LIBS_ROOT}/../../dll/Release/paddle_inference/third_party/install/yaml-cpp"
    CACHE PATH "yaml-cpp SDK for PyMSS workflows")
if (EXISTS "${RVC_YAML_ROOT}/lib/yaml-cpp.lib" AND EXISTS "${RVC_YAML_ROOT}/include/yaml-cpp/yaml.h")
    set_property(SOURCE src/models/separation_model.cpp "${PROJECT_SOURCE_DIR}/backend/models/torch/roformer/common/roformer.cpp" APPEND PROPERTY COMPILE_DEFINITIONS RVC_HAVE_DEMUCS_YAML YAML_CPP_STATIC_DEFINE)
    set_property(SOURCE src/models/separation_model.cpp "${PROJECT_SOURCE_DIR}/backend/models/torch/roformer/common/roformer.cpp" APPEND PROPERTY INCLUDE_DIRECTORIES "${RVC_YAML_ROOT}/include")
    target_link_libraries(rvc PRIVATE "${RVC_YAML_ROOT}/lib/yaml-cpp.lib")
endif ()


option(RVC_BUILD_TESTS "构建 rvc 数值测试（需要 RVC 仓库参考张量）" OFF)
if (RVC_BUILD_TESTS)
    message(STATUS "rvc: 数值测试需要 RVC 仓库的参考张量与模型资产，请直接在 RVC 仓库用 rvc_cpp 工程运行；voc 内默认关闭。")
endif ()

message(STATUS "rvc: 引擎库 → ${RVC_OUT_LIB}/rvc.lib")

option(RVC_BUILD_DEV_TESTS "构建 RVC 组件测试（部分测试需要外部参考张量和模型）" OFF)
if (RVC_BUILD_DEV_TESTS)
    add_library(rvc_test_support STATIC)
    voc_configure_msvc(rvc_test_support)
    target_sources(rvc_test_support PUBLIC FILE_SET CXX_MODULES BASE_DIRS test FILES test/support.ixx)
    target_link_libraries(rvc_test_support PUBLIC rvc)
    rvc_apply_options(rvc_test_support)
    foreach(_t IN ITEMS audio hubert rmvpe netg index pipeline device cuda half cuda_graph realtime_gpu variants
            rank_sync dml_audio pymss_precision checkpoint_writer train_features train_dataset train_multispeaker
            train_smoke train_resume train_netg train_discriminators train_posterior train_netg_decomp
            norm_pcm16 pm fcpe realtime realtime_pm audio_decode)
        if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/test_${_t}.cpp")
            add_executable(rvc_test_${_t} "${CMAKE_CURRENT_SOURCE_DIR}/test/test_${_t}.cpp")
            voc_configure_msvc(rvc_test_${_t})
            rvc_apply_options(rvc_test_${_t})
            rvc_apply_executable_link(rvc_test_${_t})
            target_link_libraries(rvc_test_${_t} PRIVATE rvc_test_support)
            if (VOC_BUILD_RVC AND RVC_BUILD_TRAIN)
                target_link_libraries(rvc_test_${_t} PRIVATE rvc_train)
            endif ()
            target_include_directories(rvc_test_${_t} PRIVATE
                "${CMAKE_CURRENT_SOURCE_DIR}/test"
                "${CMAKE_CURRENT_SOURCE_DIR}/src")
            set_target_properties(rvc_test_${_t} PROPERTIES
                RUNTIME_OUTPUT_DIRECTORY "$<1:${RVC_OUT_BIN}>")
            message(STATUS "rvc_train: 开发测试 rvc_test_${_t}")
        endif ()
    endforeach ()
endif ()

# index 写入器测试（只依赖 rvc 库）
if (RVC_BUILD_DEV_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/test_index_writer.cpp")
    add_executable(rvc_test_index_writer "${CMAKE_CURRENT_SOURCE_DIR}/test/test_index_writer.cpp")
    voc_configure_msvc(rvc_test_index_writer)
    rvc_apply_options(rvc_test_index_writer)
    rvc_apply_executable_link(rvc_test_index_writer)
    target_link_libraries(rvc_test_index_writer PRIVATE rvc_test_support)
    target_include_directories(rvc_test_index_writer PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/test")
    set_target_properties(rvc_test_index_writer PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "$<1:${RVC_OUT_BIN}>")
    message(STATUS "rvc_train: 开发测试 rvc_test_index_writer")
endif ()

if (TARGET rvc)
    target_link_libraries(rvc
        PUBLIC rvc_modules
        PRIVATE voc_apollo_modules voc_audio voc_audio_torch voc_bandit_modules voc_demucs_modules voc_hubert_modules voc_rmvpe_modules voc_roformer_modules voc_scnet_modules voc_vr_separator_modules voc_wav)
endif ()

if (TARGET rvc_m4a)
    target_link_libraries(rvc_m4a
        PRIVATE rvc_modules)
endif ()
