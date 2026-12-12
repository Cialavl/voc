find_package(ggml CONFIG REQUIRED PATHS "${VOC_LLAMA_ROOT}/lib/cmake/ggml" NO_DEFAULT_PATH)
if (GGML_CUDA OR GGML_SHARED_LIB)
    message(FATAL_ERROR "VOC_LLAMA_ROOT requires a static CPU GGML SDK")
endif ()

add_library(voc_ggml_graph STATIC cpu_graph.cpp)
voc_configure_msvc(voc_ggml_graph)
target_sources(voc_ggml_graph PUBLIC FILE_SET CXX_MODULES FILES cpu_graph.ixx)
target_include_directories(voc_ggml_graph SYSTEM PUBLIC "${VOC_LLAMA_ROOT}/include")
# Link exactly one registry at the final DLL, never both CPU and CPU+CUDA.
add_library(voc_ggml_cpu_runtime INTERFACE)
target_link_libraries(voc_ggml_cpu_runtime INTERFACE ggml::ggml)
