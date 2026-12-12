add_subdirectory(ctranslate2)
add_subdirectory(onnxruntime)
include(whisper/gpu.cmake)
add_subdirectory(funasr)

add_library(voc_rvc_service_modules STATIC)
voc_configure_msvc(voc_rvc_service_modules)
target_sources(voc_rvc_service_modules PUBLIC FILE_SET CXX_MODULES BASE_DIRS . FILES
    rvc/rvc_api.ixx rvc/cache.ixx)
target_link_libraries(voc_rvc_service_modules PUBLIC voc_foundation)

if (TARGET voc_torch_gpu)
    include(rvc/gpu.cmake)
    target_sources(voc_torch_gpu PRIVATE funasr/auxiliary_gpu.cpp)
    target_compile_definitions(voc_torch_gpu PRIVATE VOC_GPU_HAS_TORCH_ASR=1)
    target_link_libraries(voc_torch_gpu PRIVATE voc_uniasr_model voc_silero_vad_model voc_foundation)

    target_sources(voc_torch_gpu PRIVATE
        gsv/gpu_abi/gsv.def
        gsv/gpu_abi/synthesis.cpp
        wav2vec2/gpu_abi/ctc.cpp)
    target_compile_definitions(voc_torch_gpu PRIVATE gsv_gpu_EXPORTS VOC_GPU_HAS_GSV=1)
    target_link_libraries(voc_torch_gpu PRIVATE gsv_engine voc_gsv_modules voc_compute_api voc_ctc_model)
endif ()

voc_library(voc_backends gsv/session.cpp gsv/detail/gsv_gpu_client.cpp)
target_sources(voc_backends PUBLIC FILE_SET CXX_MODULES BASE_DIRS . FILES
    gsv/session.ixx
    gsv/detail/gsv_gpu_client.ixx)
target_link_libraries(voc_backends PUBLIC voc_gsv_contracts voc_foundation voc_gpu_runtime)
target_include_directories(voc_backends PUBLIC "${PROJECT_SOURCE_DIR}/backend/models/torch/gsv/common/include")

voc_library(voc_gsv_cpu_session gsv/cpu_session.cpp)
target_sources(voc_gsv_cpu_session PUBLIC FILE_SET CXX_MODULES FILES gsv/cpu_session.ixx)
target_link_libraries(voc_gsv_cpu_session PUBLIC voc_gsv_contracts PRIVATE gsv_engine voc_backends)

voc_library(voc_gsv_synthesis_session gsv/synthesis_session.cpp)
target_sources(voc_gsv_synthesis_session PUBLIC FILE_SET CXX_MODULES FILES gsv/synthesis_session.ixx)
target_link_libraries(voc_gsv_synthesis_session PUBLIC voc_gsv_cpu_session PRIVATE voc_backends voc_tasks)

voc_library(voc_frcrn_service enhancement/denoise.cpp)
target_sources(voc_frcrn_service PUBLIC FILE_SET CXX_MODULES FILES enhancement/denoise.ixx)
target_link_libraries(voc_frcrn_service PUBLIC voc_audio_batch_modules PRIVATE voc_frcrn_model)

voc_library(voc_rvc_conversion rvc/conversion_session.cpp)
target_link_libraries(voc_rvc_conversion PRIVATE voc_torch rvc::engine voc_rvc_service_modules voc_foundation)

voc_library(voc_inference
    funasr/transcription.cpp
    funasr/auxiliary.cpp
    rvc/rvc_runner.cpp
    rvc/utilities.cpp
    rvc/realtime_host.cpp
    rvc/realtime_session.cpp
    enhancement/enhancement.cpp
    rvc/separation.cpp
    wav2vec2/ctc_align.cpp
    whisper/detail/ct2_gpu_client.cpp
    whisper/detail/whisper_gpu_client.cpp
    whisper/asr_cache.cpp
    whisper/whisper.cpp
    "${PROJECT_SOURCE_DIR}/backend/models/ctranslate2/whisper/whisper_model.cpp")
target_sources(voc_inference PUBLIC FILE_SET CXX_MODULES BASE_DIRS .
    FILES whisper/whisper.ixx
          rvc/separation.ixx
          rvc/utilities.ixx
          longcat/longcat.ixx
          funasr/transcription.ixx
          funasr/auxiliary.ixx
          enhancement/enhancement.ixx
          wav2vec2/ctc_align.ixx
          whisper/asr_cache.ixx
          whisper/detail/detail_api.ixx)
target_link_libraries(voc_inference PUBLIC voc_audio voc_backends
    PRIVATE tvlib gsv_engine voc_ctc_model voc_rvc_conversion voc_whisper_ggml_cpu voc_funasr_native voc_funasr_api voc_uniasr_model voc_silero_vad_model
    voc_ct_transformer_modules voc_audio_models voc_torch)
target_link_libraries(voc_inference PRIVATE voc_ct2_whisper_cpu rvc::engine)
target_link_libraries(voc_inference
    PUBLIC tvlib_modules voc_frcrn_service voc_rvc_service_modules voc_whisper_modules
    PRIVATE voc_funasr_modules)
