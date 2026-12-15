voc_library(voc_synthesis
    longcat/longcat.cpp
    longcat/synthesis.cpp
    gsv/gsv.cpp)
target_link_libraries(voc_synthesis
    PUBLIC voc_longcat_service
    PRIVATE voc_application_api voc_assets voc_gsv_synthesis_contracts voc_workflow_policy voc_training)
target_sources(voc_synthesis PUBLIC FILE_SET CXX_MODULES BASE_DIRS .
    FILES longcat/synthesis.ixx)
