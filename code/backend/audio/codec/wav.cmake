if (NOT TARGET voc_wav)
    add_library(voc_wav STATIC "${CMAKE_CURRENT_LIST_DIR}/wav.cpp")
    voc_configure_msvc(voc_wav)
    target_sources(voc_wav PUBLIC FILE_SET CXX_MODULES BASE_DIRS "${CMAKE_CURRENT_LIST_DIR}"
        FILES "${CMAKE_CURRENT_LIST_DIR}/wav.ixx")
endif ()
