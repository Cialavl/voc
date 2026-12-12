if (NOT TARGET voc_ct2_cuda_runtime)
    return()
endif ()

voc_add_gpu_engine(voc_ct2_gpu)
target_sources(voc_ct2_gpu PRIVATE translation_gpu.cpp
    PRIVATE FILE_SET CXX_MODULES FILES translation_gpu.ixx)
target_compile_definitions(voc_ct2_gpu PRIVATE VOC_GPU_HAS_CT2=1)
target_link_libraries(voc_ct2_gpu PRIVATE voc_ct2_cuda_runtime)
include("${PROJECT_SOURCE_DIR}/backend/inference/backends/ctranslate2/sdk_headers.cmake")
voc_ct2_sdk_headers(voc_ct2_gpu "${VOC_CT2_STATIC_ROOT}/include")
