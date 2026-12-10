if (NOT TARGET voc_onnxruntime_cpu)
    add_library(voc_onnxruntime_cpu STATIC
        "${PROJECT_SOURCE_DIR}/lib/inference/backends/onnxruntime/ort_runtime.cpp")
    target_include_directories(voc_onnxruntime_cpu PRIVATE "${CPP_LIBS_ROOT}/onnxruntime/include")
    target_compile_features(voc_onnxruntime_cpu PRIVATE cxx_std_23)
    target_compile_options(voc_onnxruntime_cpu PRIVATE /utf-8 /permissive- /EHsc)
endif ()
