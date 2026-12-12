if (TARGET voc_onnxruntime_engine)
    voc_library(voc_onnxruntime_cpu session.cpp service.cpp)
    target_link_libraries(voc_onnxruntime_cpu PUBLIC voc_onnxruntime_api
        PRIVATE voc_onnxruntime_engine voc_gpu_runtime voc_ort_cpu_sdk)
endif ()

if (TARGET voc_ort_dml_sdk)
    voc_add_gpu_engine(voc_onnxruntime_gpu)
    target_sources(voc_onnxruntime_gpu PRIVATE service.cpp)
    target_compile_definitions(voc_onnxruntime_gpu PRIVATE VOC_GPU_HAS_ONNXRUNTIME=1)
    target_link_libraries(voc_onnxruntime_gpu PRIVATE voc_onnxruntime_engine voc_ort_dml_sdk)
endif ()
