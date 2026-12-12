add_library(voc_wav2vec2_model STATIC wav2vec2.cpp)
voc_configure_msvc(voc_wav2vec2_model)
target_link_libraries(voc_wav2vec2_model
    PUBLIC voc_wav2vec2_modules
    PRIVATE voc_torch voc_foundation voc_json)

voc_library(voc_ctc_model ctc.cpp)
target_sources(voc_ctc_model PUBLIC FILE_SET CXX_MODULES FILES ctc.ixx)
target_link_libraries(voc_ctc_model PRIVATE voc_torch)
