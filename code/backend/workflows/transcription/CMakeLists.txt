voc_library(voc_transcription gsv_asr.cpp)
target_link_libraries(voc_transcription PUBLIC voc_inference)
target_link_libraries(voc_transcription PRIVATE voc_assets voc_settings)
target_sources(voc_transcription PUBLIC FILE_SET CXX_MODULES FILES gsv_asr.ixx)

target_link_libraries(voc_transcription
    PRIVATE voc_audio voc_inference)
