add_library(voc_sherpa_onnx_cpu STATIC runtime.cpp)
target_sources(voc_sherpa_onnx_cpu PUBLIC FILE_SET CXX_MODULES FILES runtime.ixx)
