voc_library(voc_conversion
    file/rvc_conversion.cpp
    realtime/realtime.cpp
    rvc_training.cpp
    speaker_manifest.cpp)
target_link_libraries(voc_conversion PUBLIC voc_inference voc_training
    PRIVATE voc_application_api voc_assets)
target_sources(voc_conversion PUBLIC FILE_SET CXX_MODULES FILES speaker_manifest.ixx)

target_link_libraries(voc_conversion
    PUBLIC voc_tasks
    PRIVATE voc_rvc_service_modules voc_rvc_model_tools_api)
