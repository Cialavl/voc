voc_library(voc_assets
    models/model_catalog.cpp
    models/whisper_weights.cpp
    models/gsv_weight_catalog.cpp
    models/asr_model_assets.cpp
    models/gsv_model_fetch.cpp
    models/gsv_model_assets.cpp
    voices/voice_library.cpp)
target_link_libraries(voc_assets PUBLIC voc_settings voc_audio voc_model_files
    PRIVATE voc_inference)
target_sources(voc_assets PUBLIC FILE_SET CXX_MODULES BASE_DIRS . FILES
    models/asr_model_assets.ixx models/whisper_weights.ixx
    models/models_api.ixx voices/voice_library.ixx)

target_link_libraries(voc_assets
    PRIVATE voc_audio voc_gsv_synthesis_contracts voc_asr_asset_contracts
    # 音色包“可合成/可试听”判定与 LongCat 模型加载条件共用同一份纯契约（audio 层，审查 R12）。
    voc_longcat_profile_api)
