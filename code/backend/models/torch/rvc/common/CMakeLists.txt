# ============================================================================
# rvc —— RVC 变声推理引擎及其组件（原 cmake/checkpoint.cmake、components.cmake、
# separation_sources.cmake 已合并到此；本目录 CMakeLists.txt 是唯一入口）。
# ============================================================================
cmake_minimum_required(VERSION 4.5)

if (NOT TARGET voc_torch)
    message(FATAL_ERROR "backend/models/torch/rvc/common 需要在 voc 顶层定义 voc_torch 之后再 add_subdirectory")
endif ()

set(RVC_OUT_LIB "${VOC_ARTIFACT_DIR}/lib")

function(rvc_apply_options target_name)
    set(model_dir "${CMAKE_CURRENT_FUNCTION_LIST_DIR}")
    target_include_directories(${target_name}
        PUBLIC "${model_dir}/include"
        PRIVATE "${model_dir}/src" "${PROJECT_SOURCE_DIR}" "${model_dir}/src/models")
endfunction()

set(ort_models "${PROJECT_SOURCE_DIR}/backend/models/onnxruntime")
set(rvc_graph_dir "${ort_models}/rvc")

# ---- 检查点读写基础库（原 cmake/checkpoint.cmake）----
set(rvc_checkpoint_sources "${CMAKE_CURRENT_LIST_DIR}/src/io")
voc_library(rvc_checkpoint_io
    "${rvc_checkpoint_sources}/checkpoint.cpp"
    "${rvc_checkpoint_sources}/checkpoint_writer.cpp"
    "${rvc_checkpoint_sources}/detail/pickle_reader.cpp"
    "${rvc_checkpoint_sources}/value.cpp")
target_link_libraries(rvc_checkpoint_io PUBLIC rvc_modules PRIVATE voc_torch)

# ---- 模型/设备/索引/DirectML/音高组件（原 cmake/components.cmake）----
voc_library(rvc_model_support
    src/core/audio.cpp src/core/audio_decode.cpp src/core/build_info.cpp)
voc_device_library(rvc_device
    SOURCES src/core/precision.cpp src/core/cuda_graph.cpp src/pipeline/offline.cpp
    LIBRARIES voc_torch rvc_modules
    DEFINITIONS RVC_WITH_CUDA=1)
rvc_apply_options(rvc_model_support)
target_compile_definitions(rvc_model_support PRIVATE RVC_VERSION_STRING="0.1.0")
target_link_libraries(rvc_model_support PUBLIC rvc_modules PRIVATE rvc_device voc_audio voc_audio_torch voc_torch)

voc_library(rvc_model_weights src/models/synthesizer_config.cpp src/models/weight_utils.cpp)
target_link_libraries(rvc_model_weights PUBLIC rvc_modules PRIVATE rvc_checkpoint_io voc_torch)

voc_library(rvc_netg_ops src/models/detail/netg/common.cpp src/models/detail/netg/flow.cpp)
target_link_libraries(rvc_netg_ops PUBLIC rvc_modules PRIVATE rvc_model_weights voc_torch)

voc_library(rvc_hubert
    ../../hubert/hubert_base/hubert.cpp
    ../../hubert/hubert_base/detail/hubert/config.cpp
    ../../hubert/hubert_base/detail/hubert/weights.cpp)
target_link_libraries(rvc_hubert PUBLIC rvc_modules PRIVATE
    voc_hubert_modules rvc_checkpoint_io rvc_model_weights voc_torch voc_json)

voc_library(rvc_rmvpe ../../rmvpe/rmvpe.cpp ../../rmvpe/detail/rmvpe/e2e_model.cpp)
target_link_libraries(rvc_rmvpe PUBLIC rvc_modules PRIVATE voc_rmvpe_modules voc_torch)

voc_library(rvc_pitch src/models/pm.cpp)
target_link_libraries(rvc_pitch PUBLIC rvc_modules PRIVATE voc_torch)

voc_library(rvc_directml "${rvc_graph_dir}/ort_dml.cpp" "${rvc_graph_dir}/dml_assets.cpp")
target_sources(rvc_directml PRIVATE
    "${ort_models}/detail/features.cpp"
    "${ort_models}/hubert/hubert.cpp"
    "${ort_models}/rmvpe/rmvpe.cpp"
    "${ort_models}/fcpe/fcpe.cpp")
target_link_libraries(rvc_directml PUBLIC rvc_modules PRIVATE
    rvc_model_weights voc_onnxruntime_cpu voc_torch voc_json)

voc_library(rvc_index
    src/index/detail/binary_reader.cpp src/index/detail/index_file.cpp
    src/index/detail/index_writer.cpp src/index/detail/l2_kernel.cpp
    src/index/index.cpp src/index/index_match.cpp src/index/index_naming.cpp)
target_sources(rvc_index PRIVATE FILE_SET CXX_MODULES BASE_DIRS src/index/detail FILES
    src/index/detail/binary_reader.ixx src/index/detail/index_file.ixx)
target_link_libraries(rvc_index PUBLIC rvc_modules PRIVATE rvc_model_support voc_torch)

# ---- 分离模型源与共享库（原 cmake/separation_sources.cmake）----
get_filename_component(VOC_MODELS_DIR "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
set(RVC_SEPARATION_SOURCES
    "${VOC_MODELS_DIR}/roformer/common/roformer.cpp"
    "${VOC_MODELS_DIR}/roformer/bs_roformer/hyperace.cpp"
    "${VOC_MODELS_DIR}/demucs/htdemucs/htdemucs.cpp"
    "${VOC_MODELS_DIR}/bandit/common/bandit.cpp"
    "${VOC_MODELS_DIR}/scnet/scnet.cpp"
    "${VOC_MODELS_DIR}/apollo/apollo.cpp")
set(RVC_LEGACY_SEPARATION_SOURCES
    "${VOC_MODELS_DIR}/demucs/common/wave_demucs.cpp"
    "${VOC_MODELS_DIR}/vr_separator/vr_separator.cpp")
# YAML 解析和全部分离模型在两个引擎、两种设备之间共享。
voc_device_library(voc_roformer_attention
    SOURCES "${VOC_MODELS_DIR}/roformer/common/attention.cpp"
    LIBRARIES voc_torch
    DEFINITIONS RVC_WITH_CUDA=1)
voc_library(voc_separation_models ${RVC_SEPARATION_SOURCES})
target_link_libraries(voc_separation_models PRIVATE
    voc_torch voc_roformer_attention rvc_modules rvc_checkpoint_io
    voc_roformer_modules voc_apollo_modules voc_bandit_modules voc_demucs_modules voc_scnet_modules)

# ---- rvc 静态库 ----
set(RVC_LIB_SOURCES
    src/core/torchgate.cpp
    src/io/audio_encoder.cpp
    src/io/encoder_probe.cpp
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
    src/pipeline/realtime.cpp
    src/pipeline/separation.cpp)
add_library(rvc STATIC ${RVC_LIB_SOURCES}
    "${PROJECT_SOURCE_DIR}/backend/models/torch/fcpe/fcpe.cpp"
    ${RVC_LEGACY_SEPARATION_SOURCES})
voc_configure_msvc(rvc)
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
target_link_libraries(rvc PRIVATE voc_torch voc_separation_models PUBLIC rvc_modules rvc_model_support rvc_model_weights rvc_checkpoint_io
    rvc_hubert rvc_rmvpe rvc_pitch rvc_directml rvc_index rvc_netg_ops)
target_link_libraries(rvc PRIVATE voc_audio voc_onnxruntime_cpu voc_json)
target_compile_definitions(rvc PUBLIC RVC_VERSION_STRING="0.1.0")
set_target_properties(rvc PROPERTIES
    ARCHIVE_OUTPUT_DIRECTORY "$<1:${RVC_OUT_LIB}>")

# PyMSS 音源分离的 yaml-cpp 支持属于 rvc 引擎本身（GUI 音源分离也用），与工具开关无关。
set(RVC_YAML_ROOT "${CPP_LIBS_ROOT}/../../dll/Release/paddle_inference/third_party/install/yaml-cpp"
    CACHE PATH "yaml-cpp SDK for PyMSS workflows")
if (EXISTS "${RVC_YAML_ROOT}/lib/yaml-cpp.lib" AND EXISTS "${RVC_YAML_ROOT}/include/yaml-cpp/yaml.h")
    set_property(SOURCE src/models/separation_model.cpp "${PROJECT_SOURCE_DIR}/backend/models/torch/roformer/common/roformer.cpp" APPEND PROPERTY COMPILE_DEFINITIONS RVC_HAVE_DEMUCS_YAML YAML_CPP_STATIC_DEFINE)
    set_property(SOURCE src/models/separation_model.cpp "${PROJECT_SOURCE_DIR}/backend/models/torch/roformer/common/roformer.cpp" APPEND PROPERTY INCLUDE_DIRECTORIES "${RVC_YAML_ROOT}/include")
    target_link_libraries(rvc PRIVATE "${RVC_YAML_ROOT}/lib/yaml-cpp.lib")
    target_link_libraries(voc_separation_models PRIVATE "${RVC_YAML_ROOT}/lib/yaml-cpp.lib")
endif ()

message(STATUS "rvc: 引擎库 → ${RVC_OUT_LIB}/rvc.lib")

option(RVC_BUILD_DEV_TESTS "构建 RVC 组件测试（部分测试需要外部参考张量和模型）" OFF)
if (RVC_BUILD_DEV_TESTS)
    add_library(rvc_test_support STATIC)
    voc_configure_msvc(rvc_test_support)
    target_sources(rvc_test_support PUBLIC FILE_SET CXX_MODULES BASE_DIRS test FILES test/support.ixx)
    target_link_libraries(rvc_test_support PUBLIC rvc PRIVATE voc_torch)
    rvc_apply_options(rvc_test_support)
    foreach (name IN ITEMS audio hubert rmvpe netg index index_writer pipeline device cuda half cuda_graph
            realtime_gpu variants rank_sync dml_audio pymss_precision checkpoint_writer train_features
            train_dataset train_multispeaker train_smoke train_resume train_netg train_discriminators
            train_posterior train_netg_decomp norm_pcm16 pm fcpe realtime realtime_pm audio_decode)
        set(test_target rvc_test_${name})
        add_executable(${test_target} test/test_${name}.cpp
            "${PROJECT_SOURCE_DIR}/backend/inference/backends/torch/link_stubs.cpp")
        voc_configure_msvc(${test_target})
        rvc_apply_options(${test_target})
        target_include_directories(${test_target} PRIVATE test)
        target_link_libraries(${test_target} PRIVATE rvc voc_torch voc_torch_script voc_json rvc_test_support voc_foundation)
        if (NOT name STREQUAL "index_writer")
            target_link_libraries(${test_target} PRIVATE rvc_train voc_compute_rvc_internal voc_training_policy)
        endif ()
        target_link_options(${test_target} PRIVATE /STACK:16777216
            /WHOLEARCHIVE:torch.lib /WHOLEARCHIVE:torch_cpu.lib /WHOLEARCHIVE:c10.lib)
        target_compile_definitions(${test_target} PRIVATE VOC_STUB_CUDART=1)
        set_target_properties(${test_target} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "$<1:${VOC_BIN_DIR}>")
    endforeach ()
endif ()

if (TARGET rvc)
    target_link_libraries(rvc
        PUBLIC rvc_modules
        PRIVATE voc_apollo_modules voc_audio voc_audio_torch voc_bandit_modules voc_demucs_modules voc_hubert_modules voc_rmvpe_modules voc_roformer_modules voc_scnet_modules voc_vr_separator_modules voc_wav)
endif ()
