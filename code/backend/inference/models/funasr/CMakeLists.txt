set(VOC_FUNASR_SOURCE_DIR "C:/Cpp_Libs/src/FunASR-a57c05bf" CACHE PATH
    "Local FunASR sources for filterbank and LFR features")
add_library(voc_funasr_features STATIC common/features.cpp)
target_sources(voc_funasr_features PUBLIC FILE_SET CXX_MODULES FILES common/features.ixx)
target_include_directories(voc_funasr_features SYSTEM PRIVATE "${VOC_FUNASR_SOURCE_DIR}/runtime/llama.cpp/funasr-common")
target_link_libraries(voc_funasr_features PUBLIC voc_ggml_graph_cpu)

add_library(voc_funasr_models STATIC fun_asr_nano/nano.cpp paraformer/paraformer.cpp)
target_sources(voc_funasr_models PUBLIC FILE_SET CXX_MODULES FILES fun_asr_nano/nano.ixx paraformer/paraformer.ixx)
target_link_libraries(voc_funasr_models PUBLIC voc_fsmn_vad voc_ggml_graph_cpu
    PRIVATE voc_funasr_features voc_llama_cpu )

add_library(voc_uniasr_cpu STATIC uniasr_yue/asr_uniasr.cpp)
target_sources(voc_uniasr_cpu PUBLIC FILE_SET CXX_MODULES FILES uniasr_yue/asr_uniasr.ixx)
if (TARGET rvc::engine)
    target_compile_definitions(voc_uniasr_cpu PRIVATE VOCSP_WITH_UNIASR)
    target_include_directories(voc_uniasr_cpu SYSTEM PRIVATE "${CPP_LIBS_ROOT}/Boost/include/boost-1_91")
    target_link_libraries(voc_uniasr_cpu PRIVATE voc_torch rvc::engine)
endif ()

target_link_libraries(voc_funasr_models
    PRIVATE voc_funasr_modules)

target_link_libraries(voc_uniasr_cpu
    PRIVATE rvc_modules)
