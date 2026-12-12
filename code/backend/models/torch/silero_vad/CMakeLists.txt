add_library(voc_silero_vad_model STATIC vad.cpp)
voc_configure_msvc(voc_silero_vad_model)
target_link_libraries(voc_silero_vad_model
    PUBLIC voc_silero_vad_modules
    PRIVATE voc_torch voc_torch_script voc_foundation)
