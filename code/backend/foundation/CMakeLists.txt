add_library(voc_foundation STATIC
    paths/fsutil.cpp
    text/text.cpp
    text/similarity.cpp
    text/text_blocks.cpp)
target_sources(voc_foundation PUBLIC FILE_SET CXX_MODULES BASE_DIRS . FILES
    paths/fsutil.ixx
    text/text.ixx
    text/similarity.ixx
    text/text_blocks.ixx)
target_compile_definitions(voc_foundation PUBLIC UNICODE _UNICODE)
add_library(voc_core ALIAS voc_foundation)
