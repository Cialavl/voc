find_package(llama CONFIG REQUIRED PATHS "${VOC_LLAMA_ROOT}/lib/cmake/llama" NO_DEFAULT_PATH)
if (LLAMA_SHARED_LIB)
    message(FATAL_ERROR "VOC_LLAMA_ROOT requires a static llama.cpp SDK")
endif ()

add_library(voc_llama_cpu STATIC session.cpp)
target_sources(voc_llama_cpu PUBLIC FILE_SET CXX_MODULES FILES session.ixx)
target_link_libraries(voc_llama_cpu PUBLIC voc_ggml_graph_cpu PRIVATE llama)
