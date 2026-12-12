voc_library(voc_synthesis
    longcat/longcat.cpp
    gsv/gsv.cpp)
target_link_libraries(voc_synthesis
    PUBLIC tvlib_modules
    PRIVATE tvlib voc_application_api voc_assets voc_training voc_gsv_synthesis_session)
target_sources(voc_synthesis PUBLIC FILE_SET CXX_MODULES BASE_DIRS .
    FILES longcat/synthesis.ixx)
