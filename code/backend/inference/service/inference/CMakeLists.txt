# Whisper/FunASR/CT2 的 GGML GPU 插件与 CT2 源（原 whisper/gpu.cmake 合并到此）。
if (TARGET voc_ggml_cuda_device)
    voc_add_gpu_engine(voc_ggml_gpu)
    target_sources(voc_ggml_gpu PRIVATE
        "${CMAKE_CURRENT_LIST_DIR}/whisper/gpu_abi/ggml.cpp"
        "${CMAKE_CURRENT_LIST_DIR}/whisper/gpu_abi/ggml.def")
    target_link_libraries(voc_ggml_gpu PRIVATE voc_whisper_ggml_cuda voc_ggml_cuda_device delayimp.lib)
    target_compile_definitions(voc_ggml_gpu PRIVATE VOC_GPU_HAS_WHISPER=1)
    target_link_options(voc_ggml_gpu PRIVATE /DELAYLOAD:cublas64_13.dll /DELAYLOAD:cublasLt64_13.dll /IGNORE:4199)
endif ()

if (TARGET voc_ct2_gpu)
    target_sources(voc_ct2_gpu PRIVATE "${CMAKE_CURRENT_LIST_DIR}/whisper/gpu_abi/ctranslate2.cpp")
    target_link_libraries(voc_ct2_gpu PRIVATE voc_ct2_whisper_cuda voc_whisper_modules)
endif ()

# CTranslate2 服务目录不再单独转发：翻译 GPU 插件已随 CT2 后端分节在 backends/ctranslate2 组装。
add_subdirectory(funasr)
add_subdirectory(longcat)

# RVC 实时会话核心（引擎/设备/自测正交拆分）：RealtimeSession 只做编排与统计；
# 设备/流在 realtime_transport，自测采集在 realtime_capture，自测编排只在 CPU 主程序。
# 同一核心静态库同时服务主程序 CPU 宿主与 GPU 插件，不再按宏裁剪 TU。
voc_library(voc_rvc_realtime_core
    rvc/realtime_session.cpp
    rvc/realtime_transport.cpp
    rvc/realtime_capture.cpp)
target_sources(voc_rvc_realtime_core PUBLIC FILE_SET CXX_MODULES BASE_DIRS . FILES
    rvc/realtime_transport.ixx rvc/realtime_capture.ixx)
target_link_libraries(voc_rvc_realtime_core PUBLIC voc_rvc_runtime_api voc_rvc_service_modules
    PRIVATE voc_foundation voc_audio voc_tasks voc_rvc_torch_backend)

if (TARGET voc_torch_gpu)
    # RVC GPU 插件源（原 rvc/gpu.cmake）
    target_sources(voc_torch_gpu PRIVATE
        "${CMAKE_CURRENT_LIST_DIR}/rvc/gpu_abi/conversion.cpp"
        "${CMAKE_CURRENT_LIST_DIR}/rvc/gpu_abi/separation.cpp"
        "${CMAKE_CURRENT_LIST_DIR}/rvc/gpu_abi/realtime.cpp")
    target_compile_definitions(voc_torch_gpu PRIVATE
        VOC_GPU_HAS_RVC=1 VOC_GPU_HAS_RVC_REALTIME=1)
    target_link_libraries(voc_torch_gpu PUBLIC voc_rvc_runtime_api)
    target_link_libraries(voc_torch_gpu PRIVATE voc_rvc_realtime_core voc_rvc_conversion voc_rvc_service_modules voc_rvc_torch_backend voc_audio rvc::engine
        ole32 uuid winmm avrt propsys)

    target_sources(voc_torch_gpu PRIVATE funasr/gpu_abi/auxiliary_gpu.cpp)
    target_compile_definitions(voc_torch_gpu PRIVATE VOC_GPU_HAS_TORCH_ASR=1)
    target_link_libraries(voc_torch_gpu PRIVATE voc_uniasr_model voc_silero_vad_model voc_foundation voc_compute_api)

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
target_link_libraries(voc_gsv_cpu_session PUBLIC voc_gsv_contracts voc_gsv_synthesis_contracts
    PRIVATE gsv_engine voc_backends)

# 纯接口模块 voc.compute.gsv.synthesis_service 定义在 compute/gsv（voc_gsv_synthesis_contracts）；
# 本实现目标只提供会话/文案定义，由组合根链接，不进入工作流链接接口。
voc_library(voc_gsv_synthesis_session gsv/synthesis_session.cpp)
target_link_libraries(voc_gsv_synthesis_session PUBLIC voc_gsv_synthesis_contracts
    PRIVATE voc_gsv_cpu_session voc_backends voc_tasks)

voc_library(voc_frcrn_service enhancement/denoise.cpp)
target_sources(voc_frcrn_service PUBLIC FILE_SET CXX_MODULES FILES enhancement/denoise.ixx)
target_link_libraries(voc_frcrn_service PUBLIC voc_audio_batch_modules PRIVATE voc_frcrn_model)

voc_library(voc_rvc_conversion rvc/conversion_session.cpp)
target_link_libraries(voc_rvc_conversion PUBLIC voc_rvc_runtime_api
    PRIVATE voc_rvc_service_modules voc_foundation voc_rvc_torch_backend)

# RVC 模型工具（merge / extract-small / 模型说明）与说话人元数据：独立于推理服务。
# 仅在需要模型资源管理的工作流/界面链接，不进入 voc_inference 或 voc_torch_gpu。
# 服务只依赖纯 DTO 端口 voc.rvc.model_tools.backend 与 tasks::Job；Torch/rvc.io
# 实现由 voc_rvc_torch_backend 提供，本目标不再直接链接 rvc::engine 或导入 rvc.io。
voc_library(voc_rvc_model_tools rvc/model_tools.cpp)
target_link_libraries(voc_rvc_model_tools PUBLIC voc_rvc_model_tools_api voc_rvc_service_modules
    PRIVATE voc_rvc_runtime_api voc_rvc_torch_backend voc_foundation voc_tasks)

# Small self-contained cache identity utility so it can be tested without
# compiling or linking the full inference stack.
voc_library(voc_asr_cache whisper/asr_cache.cpp)
target_sources(voc_asr_cache PUBLIC FILE_SET CXX_MODULES FILES whisper/asr_cache.ixx)
target_link_libraries(voc_asr_cache PUBLIC voc_whisper_modules PRIVATE voc_foundation)

voc_library(voc_inference
    funasr/transcription.cpp
    funasr/auxiliary.cpp
    rvc/rvc_runner.cpp
    rvc/utilities.cpp
    rvc/realtime_host.cpp
    rvc/realtime_selftest.cpp
    enhancement/enhancement.cpp
    rvc/separation.cpp
    wav2vec2/ctc_align.cpp
    whisper/detail/ct2_gpu_client.cpp
    whisper/detail/whisper_gpu_client.cpp
    whisper/whisper.cpp
    "${PROJECT_SOURCE_DIR}/backend/inference/backends/ctranslate2/whisper_model.cpp")
target_sources(voc_inference PUBLIC FILE_SET CXX_MODULES BASE_DIRS .
    FILES whisper/whisper.ixx
          rvc/separation.ixx
          rvc/utilities.ixx
          funasr/transcription.ixx
          funasr/auxiliary.ixx
          enhancement/enhancement.ixx
          wav2vec2/ctc_align.ixx
          whisper/detail/detail_api.ixx)
target_link_libraries(voc_inference PUBLIC voc_audio voc_backends
    PRIVATE gsv_engine voc_ctc_model voc_rvc_conversion voc_whisper_ggml_cpu voc_funasr_native voc_funasr_api voc_uniasr_model voc_silero_vad_model
    voc_ct_transformer_modules voc_audio_models voc_torch)
target_link_libraries(voc_inference PRIVATE voc_ct2_whisper_cpu rvc::engine)
target_link_libraries(voc_inference PUBLIC voc_rvc_runtime_api)
target_link_libraries(voc_inference PRIVATE voc_rvc_torch_backend voc_rvc_realtime_core voc_tasks)
target_link_libraries(voc_inference
    PUBLIC voc_frcrn_service voc_rvc_service_modules voc_whisper_modules voc_asr_cache
    PRIVATE voc_funasr_modules)
