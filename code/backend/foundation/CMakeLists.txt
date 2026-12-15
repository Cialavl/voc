add_library(voc_foundation STATIC
    gpu_adapter.cpp
    paths/fsutil.cpp
    paths/file_identity.cpp
    text/text.cpp
    text/similarity.cpp
    text/text_blocks.cpp)
voc_configure_msvc(voc_foundation)
target_sources(voc_foundation PUBLIC FILE_SET CXX_MODULES BASE_DIRS . FILES
    gpu_adapter.ixx
    paths/fsutil.ixx
    paths/file_identity.ixx
    text/text.ixx
    text/similarity.ixx
    text/text_blocks.ixx)
target_compile_definitions(voc_foundation PUBLIC UNICODE _UNICODE)
add_library(voc_core ALIAS voc_foundation)

add_library(voc_json INTERFACE)
target_compile_definitions(voc_json INTERFACE BOOST_ALL_NO_LIB)
target_include_directories(voc_json SYSTEM INTERFACE "${CPP_LIBS_ROOT}/Boost/include/boost-1_91")
target_link_libraries(voc_json INTERFACE "${CPP_LIBS_ROOT}/Boost/lib/libboost_json-vc145-mt-s-x64-1_91.lib")

voc_library(voc_annotation_data annotation.cpp)
target_sources(voc_annotation_data PUBLIC FILE_SET CXX_MODULES FILES annotation.ixx)
target_link_libraries(voc_annotation_data PRIVATE voc_json)
