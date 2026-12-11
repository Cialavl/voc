add_library(voc_onnxruntime_cpu STATIC ort_runtime.cpp)
target_sources(voc_onnxruntime_cpu PUBLIC FILE_SET CXX_MODULES FILES onnxruntime_api.ixx)
target_include_directories(voc_onnxruntime_cpu SYSTEM PRIVATE "${CPP_LIBS_ROOT}/onnxruntime/include")
