voc_library(voc_application_api)
target_sources(voc_application_api PUBLIC FILE_SET CXX_MODULES FILES workflows_api.ixx)
target_link_libraries(voc_application_api PUBLIC
    voc_gsv_cpu_session voc_settings voc_assets voc_enhancement voc_workshop voc_training)

add_subdirectory(settings)
add_subdirectory(transcription)
add_subdirectory(assets)
add_subdirectory(synthesis)
add_subdirectory(conversion)
add_subdirectory(enhancement)
add_subdirectory(workshop)

voc_library(voc_application
    application.cpp
    assets/history/assets.cpp
    workshop/voice_export/voice_factory.cpp
    support.cpp)
target_link_libraries(voc_application PUBLIC voc_application_api voc_settings voc_assets voc_workshop
    voc_synthesis voc_conversion)

target_link_libraries(voc_application_api
    PUBLIC tvlib_modules voc_audio voc_backends voc_gsv_contracts voc_rvc_service_modules voc_tasks)

target_link_libraries(voc_application
    PRIVATE voc_audio)
