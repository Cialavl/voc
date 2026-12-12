# The SDK and native interfaces are private dependencies of the compute implementations.
voc_library(voc_compute_runtime runtime.cpp replica_group.cpp)
target_sources(voc_compute_runtime PUBLIC FILE_SET CXX_MODULES FILES parallel.ixx)
target_link_libraries(voc_compute_runtime PUBLIC voc_compute_api PRIVATE voc_torch)

add_subdirectory(gsv)
add_subdirectory(rvc)
