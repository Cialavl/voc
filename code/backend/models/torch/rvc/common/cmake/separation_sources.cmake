get_filename_component(VOC_MODELS_DIR "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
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
