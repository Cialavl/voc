add_library(voc_tasks STATIC tasks.cpp)
target_sources(voc_tasks PUBLIC FILE_SET CXX_MODULES FILES tasks.ixx)
target_compile_definitions(voc_tasks PUBLIC UNICODE _UNICODE)
target_sources(voc_tasks PRIVATE FILE_SET task_detail TYPE CXX_MODULES FILES executor.ixx)
