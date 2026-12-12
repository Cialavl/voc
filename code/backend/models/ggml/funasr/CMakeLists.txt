set(VOC_FUNASR_SOURCE_DIR "C:/Cpp_Libs/src/FunASR-a57c05bf" CACHE PATH
    "Local FunASR sources for filterbank and LFR features")
add_library(voc_funasr_features STATIC common/features.cpp)
voc_configure_msvc(voc_funasr_features)
target_sources(voc_funasr_features PUBLIC FILE_SET CXX_MODULES FILES common/features.ixx)
target_include_directories(voc_funasr_features SYSTEM PRIVATE "${VOC_FUNASR_SOURCE_DIR}/runtime/llama.cpp/funasr-common")
target_link_libraries(voc_funasr_features PUBLIC voc_ggml_graph)

add_library(voc_funasr_models STATIC fun_asr_nano/nano.cpp paraformer/paraformer.cpp)
voc_configure_msvc(voc_funasr_models)
target_sources(voc_funasr_models PUBLIC FILE_SET CXX_MODULES FILES fun_asr_nano/nano.ixx paraformer/paraformer.ixx)
target_link_libraries(voc_funasr_models PUBLIC voc_fsmn_vad voc_ggml_graph
    PRIVATE voc_funasr_features voc_llama_session )

target_link_libraries(voc_funasr_models PRIVATE voc_funasr_modules)
