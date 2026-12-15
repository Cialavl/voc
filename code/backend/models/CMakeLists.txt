# 模型层编排。原 interfaces.cmake（及 models/torch、models/* 下各 interfaces.cmake）已合并到此；
# 各模型实现与后端库规则保留在各自 CMakeLists.txt。
function(voc_model_modules target)
    list(TRANSFORM ARGN PREPEND "${CMAKE_CURRENT_LIST_DIR}/")
    add_library(${target} STATIC EXCLUDE_FROM_ALL)
    voc_configure_msvc(${target})
    target_sources(${target} PUBLIC FILE_SET CXX_MODULES
        BASE_DIRS "${CMAKE_CURRENT_FUNCTION_LIST_DIR}" FILES ${ARGN})
    target_compile_definitions(${target} PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN UNICODE _UNICODE)
endfunction()

# ---- 模型接口模块（全部位于 backend/models 下；相对路径以本目录为基准）----
voc_model_modules(voc_whisper_modules
    detail/whisper/types.ixx
    ctranslate2/whisper/ctranslate2_api.ixx
    ctranslate2/whisper/native.ixx)
voc_model_modules(voc_funasr_modules ggml/funasr/common/gguf_files.ixx)
voc_model_modules(voc_ct_transformer_modules
    onnxruntime/ct_transformer/punctuation/asr_punctuation.ixx)
voc_model_modules(voc_g2pw_modules onnxruntime/g2pw/g2pw.ixx)
target_link_libraries(voc_g2pw_modules PUBLIC voc_gsv_frontend_types)
voc_model_modules(voc_apollo_modules torch/apollo/apollo.ixx)
voc_model_modules(voc_bandit_modules torch/bandit/common/bandit.ixx)
voc_model_modules(voc_demucs_modules
    torch/demucs/common/wave_demucs.ixx
    torch/demucs/htdemucs/htdemucs.ixx)
target_link_libraries(voc_demucs_modules PUBLIC rvc_modules)
voc_model_modules(voc_frcrn_modules torch/frcrn/speech_frcrn_ans_cirm_16k/denoise.ixx)

# Pure project contracts for GSV live in compute/gsv/contracts (voc_gsv_contracts),
# owned by the compute layer; model/runtime targets consume that contract target.
voc_model_modules(voc_gsv_frontend_types
    torch/gsv/common/src/frontend/data/data_api.ixx
    torch/gsv/common/src/frontend/frontend_types_types.ixx
    torch/gsv/common/src/frontend/utf8.ixx)
voc_model_modules(voc_gsv_zh_api torch/gsv/common/src/frontend/zh/zh_api.ixx)
target_link_libraries(voc_gsv_zh_api PUBLIC voc_gsv_frontend_types voc_g2pw_modules)
voc_model_modules(voc_gsv_modules
    torch/gsv/common/frontend_data/symbols.ixx
    torch/gsv/common/src/frontend/bert_input.ixx
    torch/gsv/common/src/frontend/en/en_api.ixx
    torch/gsv/common/src/frontend/frontend_types.ixx
    torch/gsv/common/src/frontend/frontend_cli.ixx
    torch/gsv/common/src/frontend/ja/japanese.ixx
    torch/gsv/common/src/frontend/ko/korean.ixx
    torch/gsv/common/src/frontend/lang/lang_api.ixx
    torch/gsv/common/src/frontend/yue/cantonese.ixx
    torch/gsv/common/acoustic/chunk_plan.ixx
    torch/gsv/common/t2s/plan.ixx
    torch/gsv/common/src/model/model_api.ixx
    torch/gsv/common/src/pipeline/pipeline_api.ixx
    torch/gsv/v5dev/cfm_schedule.ixx
    torch/gsv/v5turbo/cfm_schedule.ixx
    torch/gsv/common/acoustic/acoustic.ixx
    torch/gsv/common/acoustic/checkpoint.ixx
    torch/gsv/common/reference_audio/reference_audio.ixx
    torch/gsv/common/t2s/checkpoint.ixx
    torch/gsv/common/t2s/t2s.ixx
    torch/gsv/common/text_features/text_features.ixx
    torch/gsv/common/src/model/model_api_types.ixx
    torch/gsv/common/src/pipeline/pipeline_api_types.ixx)
target_link_libraries(voc_gsv_modules
    PUBLIC rvc_modules voc_audio_torch voc_gsv_zh_api voc_gsv_contracts voc_gsv_frontend_types)
target_link_libraries(voc_gsv_modules PUBLIC voc_neural_g2p_english)

voc_model_modules(voc_hubert_modules
    torch/hubert/hubert_base/detail/hubert/config.ixx
    torch/hubert/hubert_base/detail/hubert/weights.ixx)
target_link_libraries(voc_hubert_modules PUBLIC rvc_modules)
voc_model_modules(voc_rmvpe_modules torch/rmvpe/detail/rmvpe/e2e_model.ixx)
# HyperACE is a private header/implementation pair consumed only by the
# roformer and separation libraries; no public module remains.
add_library(voc_roformer_modules INTERFACE)
voc_model_modules(voc_rvc_index_contracts torch/rvc/common/include/rvc/index/index_api.ixx)
voc_model_modules(voc_rvc_paths torch/rvc/common/include/rvc/core/core_api.ixx)
# RVC 推理/管线的纯项目合同：不包含 Torch 类型，也不链接 voc_torch_headers。
# 服务、GPU ABI 和模型模块共享这里的 Device/DataType/DeviceIndex、
# AudioFormat/探测声明、模型选项与 Separation 控制合同。
voc_model_modules(voc_rvc_runtime_contracts
    torch/rvc/common/include/rvc/runtime/runtime_api.ixx
    torch/rvc/common/include/rvc/io/format_api.ixx
    torch/rvc/common/include/rvc/io/probe_api.ixx
    torch/rvc/common/include/rvc/models/models_api.ixx
    torch/rvc/common/include/rvc/pipeline/separation_api.ixx)
target_sources(voc_rvc_paths PRIVATE "${CMAKE_CURRENT_LIST_DIR}/torch/rvc/common/src/core/utf8_path.cpp")
voc_model_modules(rvc_modules
    torch/rvc/common/rvc.ixx
    onnxruntime/rvc/dml_assets.ixx
    torch/rvc/common/src/index/detail/l2_kernel.ixx
    torch/rvc/common/src/pipeline/pitch.ixx
    torch/rvc/v1/content_features.ixx
    torch/rvc/v2/content_features.ixx
    torch/rvc/common/include/rvc/core/core_api_types.ixx
    torch/rvc/common/include/rvc/index/index_api_types.ixx
    torch/rvc/common/include/rvc/io/io_api.ixx
    onnxruntime/rvc/dml_api.ixx
    torch/rvc/common/include/rvc/models/fcpe.ixx
    torch/rvc/common/include/rvc/models/hubert.ixx
    torch/rvc/common/include/rvc/models/rmvpe.ixx
    torch/rvc/common/include/rvc/models/roformer.ixx
    torch/rvc/common/include/rvc/models/separation_model.ixx
    torch/rvc/common/include/rvc/models/synthesizer.ixx
    torch/rvc/common/include/rvc/models/synthesizer_config.ixx
    torch/rvc/common/include/rvc/models/vr_dsp.ixx
    torch/rvc/common/include/rvc/models/vr_network.ixx
    torch/rvc/common/include/rvc/pipeline/pipeline_api.ixx
    torch/rvc/common/src/io/detail/pickle_reader.ixx
    torch/rvc/common/src/models/detail/detail_api.ixx
    torch/rvc/common/src/models/detail/netg/netg_api.ixx)
target_link_libraries(rvc_modules PUBLIC voc_rvc_runtime_contracts voc_rvc_index_contracts voc_rvc_paths)
voc_model_modules(voc_scnet_modules torch/scnet/scnet.ixx)
voc_model_modules(voc_silero_vad_modules torch/silero_vad/vad.ixx)
voc_model_modules(voc_uvr_modules
    torch/uvr/hp2/uvr_hp2.ixx
    onnxruntime/uvr/foxjoy/uvr_foxjoy.ixx)
voc_model_modules(voc_vr_separator_modules
    torch/vr_separator/vr_presets.ixx
    torch/vr_separator/vr_separator.ixx)
target_link_libraries(voc_vr_separator_modules PUBLIC rvc_modules)
voc_model_modules(voc_wav2vec2_modules torch/wav2vec2/zh_ctc/wav2vec2.ixx)

# Only native model interfaces need the LibTorch include directories.
foreach (target IN ITEMS voc_apollo_modules voc_bandit_modules voc_demucs_modules
        voc_gsv_modules voc_hubert_modules voc_rmvpe_modules
        rvc_modules voc_scnet_modules voc_uvr_modules voc_vr_separator_modules)
    target_link_libraries(${target} PRIVATE voc_torch_headers)
endforeach ()
# Roformer's former module interface became a private header pair; its
# compatibility interface target must use the INTERFACE keyword.
if (TARGET voc_roformer_modules)
    target_link_libraries(voc_roformer_modules INTERFACE voc_torch_headers)
endif ()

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
add_subdirectory(torch/rvc/inference)
add_subdirectory(torch/rvc/training)
add_subdirectory(torch/gsv/training)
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
