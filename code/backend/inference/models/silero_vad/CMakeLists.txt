add_library(voc_silero_vad_model STATIC vad.cpp)
target_link_libraries(voc_silero_vad_model
    PUBLIC voc_silero_vad_modules
    PRIVATE voc_torch_script voc_foundation)
