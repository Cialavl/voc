voc_library(voc_assets
    models/model_catalog.cpp
    models/whisper_weights.cpp
    models/gsv_weight_catalog.cpp
    models/asr_model_assets.cpp
    models/gsv_model_fetch.cpp
    models/gsv_model_assets.cpp
    voices/voice_library.cpp)
target_link_libraries(voc_assets PUBLIC voc_settings voc_audio voc_model_files
    PRIVATE voc_inference voc_training)
target_sources(voc_assets PUBLIC FILE_SET CXX_MODULES BASE_DIRS . FILES
    models/asr_model_assets.ixx models/whisper_weights.ixx
    models/models_api.ixx voices/voice_library.ixx)

target_link_libraries(voc_assets
    PRIVATE voc_audio voc_funasr_modules voc_gsv_contracts)
