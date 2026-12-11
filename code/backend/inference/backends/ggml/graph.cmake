find_package(ggml CONFIG REQUIRED PATHS "${VOC_LLAMA_ROOT}/lib/cmake/ggml" NO_DEFAULT_PATH)
if (GGML_CUDA OR GGML_SHARED_LIB)
    message(FATAL_ERROR "VOC_LLAMA_ROOT requires a static CPU GGML SDK")
endif ()

add_library(voc_ggml_graph_cpu STATIC cpu_graph.cpp)
target_sources(voc_ggml_graph_cpu PUBLIC FILE_SET CXX_MODULES FILES cpu_graph.ixx)
target_link_libraries(voc_ggml_graph_cpu PUBLIC ggml::ggml)
