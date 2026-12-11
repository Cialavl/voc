function(voc_model_modules target)
    list(TRANSFORM ARGN PREPEND "${CMAKE_CURRENT_LIST_DIR}/")
    add_library(${target} STATIC EXCLUDE_FROM_ALL)
    target_sources(${target} PUBLIC FILE_SET CXX_MODULES
        BASE_DIRS "${CMAKE_CURRENT_LIST_DIR}" FILES ${ARGN})
    target_compile_definitions(${target} PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN UNICODE _UNICODE BOOST_ALL_NO_LIB)
    target_include_directories(${target} SYSTEM PRIVATE
        "${LIBTORCH_ROOT}/include" "${LIBTORCH_ROOT}/include/torch/csrc/api/include"
        "${CPP_LIBS_ROOT}/Boost/include/boost-1_91" "${CPP_LIBS_ROOT}/onnxruntime/include")
endfunction()

include(interfaces.cmake)

if (NOT VOC_GPU_BUILD_ONLY)
    set(TVLIB_OUTPUT_DIR "${VOC_OUTPUT_ROOT}")
    set(TVLIB_BUILD_TOOLS OFF CACHE BOOL "构建 tvlib 的示例工具 tv_demo（voc 默认不需要）")
    add_subdirectory(longcat/longcat_3.5b "${CMAKE_BINARY_DIR}/tvlib")
    add_subdirectory(longcat/longcat_3.5b/profile)
endif ()

option(VOC_BUILD_RVC "构建 RVC 变声引擎" ON)
if (VOC_BUILD_RVC)
    add_subdirectory(rvc/common "${CMAKE_BINARY_DIR}/rvc")
endif ()
add_subdirectory(g2pw)
add_subdirectory(neural_g2p/english)
add_subdirectory(fasttext/lid_176)
add_subdirectory(gsv/common "${CMAKE_BINARY_DIR}/gsv")
add_subdirectory(whisper/ggml)

if (VOC_GPU_BUILD_ONLY)
    return()
endif ()
add_subdirectory(funasr)
add_subdirectory(fsmn_vad)
add_subdirectory(silero_vad)
add_subdirectory(wav2vec2/zh_ctc)

voc_library(voc_audio_models
    frcrn/speech_frcrn_ans_cirm_16k/denoise.cpp
    uvr/hp2/uvr_hp2.cpp
    uvr/foxjoy/uvr_foxjoy.cpp
    ct_transformer/punctuation/asr_punctuation.cpp)
target_include_directories(voc_audio_models PRIVATE
    rvc/common/src/models
    "${CPP_LIBS_ROOT}/onnxruntime/include")
target_link_libraries(voc_audio_models PRIVATE gsv_core gsv_checkpoint_io voc_onnxruntime_cpu voc_sherpa_onnx_cpu voc_foundation)
add_dependencies(voc_audio_models voc_punctuation_runtime)

target_link_libraries(voc_audio_models
    PRIVATE rvc_modules voc_audio_batch_modules voc_audio_torch voc_ct_transformer_modules voc_frcrn_modules voc_gsv_modules voc_uvr_modules)
