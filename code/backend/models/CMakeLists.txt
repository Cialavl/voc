function(voc_model_modules target)
    list(TRANSFORM ARGN PREPEND "${CMAKE_CURRENT_LIST_DIR}/")
    add_library(${target} STATIC EXCLUDE_FROM_ALL)
    voc_configure_msvc(${target})
    target_sources(${target} PUBLIC FILE_SET CXX_MODULES
        BASE_DIRS "${CMAKE_CURRENT_FUNCTION_LIST_DIR}" FILES ${ARGN})
    target_compile_definitions(${target} PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN UNICODE _UNICODE)
endfunction()

include(interfaces.cmake)
include(torch/rvc/common/cmake/checkpoint.cmake)
add_subdirectory(ggml/whisper)
add_subdirectory(ggml/fsmn_vad)
add_subdirectory(ggml/funasr)
add_subdirectory(ctranslate2/whisper)

set(TVLIB_OUTPUT_DIR "${VOC_ARTIFACT_DIR}")
set(TVLIB_BUILD_TOOLS OFF CACHE BOOL "构建 tvlib 的示例工具 tv_demo（voc 默认不需要）")
add_subdirectory(torch/longcat/longcat_3.5b "${CMAKE_BINARY_DIR}/tvlib")
add_subdirectory(torch/longcat/longcat_3.5b/profile)

add_subdirectory(torch/rvc/common "${CMAKE_BINARY_DIR}/rvc")
add_subdirectory(onnxruntime/g2pw)
add_subdirectory(native/neural_g2p/english)
add_subdirectory(native/fasttext/lid_176)
add_subdirectory(torch/gsv/common "${CMAKE_BINARY_DIR}/gsv")
add_subdirectory(torch/funasr)
add_subdirectory(torch/silero_vad)
add_subdirectory(torch/wav2vec2/zh_ctc)

voc_library(voc_frcrn_model torch/frcrn/speech_frcrn_ans_cirm_16k/denoise.cpp)
target_link_libraries(voc_frcrn_model PRIVATE
    voc_torch gsv_model_runtime rvc_checkpoint_io rvc_modules voc_audio_batch_modules
    voc_frcrn_modules voc_gsv_modules voc_audio_torch)

set(VOC_SHERPA_ONNX_ROOT "${CPP_LIBS_ROOT}/sherpa-onnx-1.12.20" CACHE PATH
    "CT-Transformer punctuation pre- and post-processing SDK")
voc_library(voc_audio_models
    torch/uvr/hp2/uvr_hp2.cpp
    onnxruntime/uvr/foxjoy/uvr_foxjoy.cpp
    onnxruntime/ct_transformer/punctuation/asr_punctuation.cpp)
target_include_directories(voc_audio_models PRIVATE
    "${VOC_SHERPA_ONNX_ROOT}/include"
    torch/rvc/common/src/models)
target_link_libraries(voc_audio_models PRIVATE voc_torch gsv_core rvc_checkpoint_io voc_onnxruntime_cpu voc_foundation
    "${VOC_SHERPA_ONNX_ROOT}/lib/sherpa-onnx-punctuation.lib")

target_link_libraries(voc_audio_models
    PRIVATE rvc_modules voc_audio_batch_modules voc_audio_torch voc_ct_transformer_modules voc_gsv_modules voc_uvr_modules)
