voc_model_modules(voc_hubert_modules
    hubert_base/detail/hubert/config.ixx
    hubert_base/detail/hubert/weights.ixx)
target_link_libraries(voc_hubert_modules
    PUBLIC rvc_modules)
