voc_library(voc_enhancement separation_job.cpp)
target_sources(voc_enhancement PUBLIC FILE_SET CXX_MODULES FILES separation_job.ixx)
target_link_libraries(voc_enhancement
    PUBLIC voc_rvc_service_modules voc_tasks
    PRIVATE voc_inference)
