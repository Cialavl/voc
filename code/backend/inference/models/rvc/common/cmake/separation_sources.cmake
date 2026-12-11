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
