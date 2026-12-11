voc_model_modules(voc_demucs_modules
    common/wave_demucs.ixx
    htdemucs/htdemucs.ixx)
target_link_libraries(voc_demucs_modules
    PUBLIC rvc_modules)
