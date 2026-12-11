voc_library(voc_synthesis
    longcat/longcat.cpp
    gsv/gsv.cpp)
target_link_libraries(voc_synthesis PUBLIC voc_inference
    PRIVATE voc_application_api voc_assets voc_training)
target_sources(voc_synthesis PUBLIC FILE_SET CXX_MODULES BASE_DIRS .
    FILES longcat/synthesis.ixx)

target_link_libraries(voc_synthesis
    PRIVATE voc_backends voc_gsv_contracts)
