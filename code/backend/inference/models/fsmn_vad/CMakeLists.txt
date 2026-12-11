add_library(voc_fsmn_vad STATIC fsmn_vad.cpp)
target_sources(voc_fsmn_vad PUBLIC FILE_SET CXX_MODULES FILES fsmn_vad.ixx)
target_link_libraries(voc_fsmn_vad PUBLIC voc_ggml_graph_cpu PRIVATE voc_funasr_features)
