add_library(voc_onnxruntime_api STATIC)
voc_configure_msvc(voc_onnxruntime_api)
target_sources(voc_onnxruntime_api PUBLIC FILE_SET CXX_MODULES FILES onnxruntime_api.ixx)
add_library(voc_ort_headers INTERFACE)
target_include_directories(voc_ort_headers SYSTEM INTERFACE "${CPP_LIBS_ROOT}/onnxruntime/include")

# The same static engine is linked against one ORT variant per final binary.
voc_library(voc_onnxruntime_engine ort_runtime.cpp)
target_sources(voc_onnxruntime_engine PUBLIC FILE_SET CXX_MODULES FILES native.ixx)
target_link_libraries(voc_onnxruntime_engine PUBLIC voc_onnxruntime_api PRIVATE voc_ort_headers)

add_library(voc_ort_cpu_sdk INTERFACE)
target_link_libraries(voc_ort_cpu_sdk INTERFACE "${CPP_LIBS_ROOT}/onnxruntime/lib/onnxruntime.lib")
