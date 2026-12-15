# llama.cpp 会话封装（原 cpu.cmake 合并到此）。
find_package(llama CONFIG REQUIRED PATHS "${VOC_LLAMA_ROOT}/lib/cmake/llama" NO_DEFAULT_PATH)
if (LLAMA_SHARED_LIB)
    message(FATAL_ERROR "VOC_LLAMA_ROOT requires a static llama.cpp SDK")
endif ()

add_library(voc_llama_session STATIC session.cpp)
voc_configure_msvc(voc_llama_session)
target_sources(voc_llama_session PUBLIC FILE_SET CXX_MODULES FILES session.ixx)
# llama's imported target also pulls in its CPU registry. Only take its archive here.
get_target_property(voc_llama_archive llama IMPORTED_LOCATION)
target_link_libraries(voc_llama_session PUBLIC voc_ggml_execution PRIVATE voc_ggml_graph "${voc_llama_archive}")
target_include_directories(voc_llama_session SYSTEM PRIVATE "${VOC_LLAMA_ROOT}/include")
