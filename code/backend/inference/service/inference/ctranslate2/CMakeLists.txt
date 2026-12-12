if (NOT TARGET voc_ct2_cuda_runtime)
    return()
endif ()

voc_add_gpu_engine(voc_ct2_gpu)
target_sources(voc_ct2_gpu PRIVATE translation_gpu.cpp
    PRIVATE FILE_SET CXX_MODULES FILES translation_gpu.ixx)
target_compile_definitions(voc_ct2_gpu PRIVATE VOC_GPU_HAS_CT2=1)
target_link_libraries(voc_ct2_gpu PRIVATE voc_ct2_cuda_runtime)
include("${PROJECT_SOURCE_DIR}/backend/inference/backends/ctranslate2/sdk_headers.cmake")
if (VOC_CT2_STATIC)
    voc_ct2_sdk_headers(voc_ct2_gpu "${VOC_CT2_STATIC_ROOT}/include")
else ()
    voc_ct2_sdk_headers(voc_ct2_gpu "${VOC_CT2_ROOT}/include")
    add_custom_command(TARGET voc_ct2_gpu POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${VOC_CT2_ROOT}/bin/ctranslate2.dll" "$<TARGET_FILE_DIR:voc_ct2_gpu>")
    foreach (ct2_dep IN ITEMS cublas64_13.dll cublasLt64_13.dll cudart64_13.dll
            nvrtc64_130_0.dll nvrtc-builtins64_133.dll libiomp5md.dll)
        if (EXISTS "${VOC_CT2_ROOT}/bin/${ct2_dep}")
            add_custom_command(TARGET voc_ct2_gpu POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${VOC_CT2_ROOT}/bin/${ct2_dep}" "$<TARGET_FILE_DIR:voc_ct2_gpu>")
        endif ()
    endforeach ()
    if (EXISTS "${VOC_CT2_ROOT}/LICENSE")
        add_custom_command(TARGET voc_ct2_gpu POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${VOC_CT2_ROOT}/LICENSE" "$<TARGET_FILE_DIR:voc_ct2_gpu>/LICENSE.CTranslate2.txt")
    endif ()
endif ()
