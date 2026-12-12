if (VOC_BUILD_VOC_GPU)
    voc_add_gpu_engine(voc_ggml_gpu)
    target_sources(voc_ggml_gpu PRIVATE
        "${CMAKE_CURRENT_LIST_DIR}/gpu_abi/ggml.cpp"
        "${CMAKE_CURRENT_LIST_DIR}/gpu_abi/ggml.def")
    target_link_libraries(voc_ggml_gpu PRIVATE voc_whisper_ggml_cuda voc_ggml_cuda_device delayimp.lib)
    target_compile_definitions(voc_ggml_gpu PRIVATE VOC_GPU_BUILD=1 VOC_GPU_HAS_WHISPER=1)
    target_link_options(voc_ggml_gpu PRIVATE /DELAYLOAD:cublas64_13.dll /DELAYLOAD:cublasLt64_13.dll /IGNORE:4199)
endif ()

if (TARGET voc_ct2_gpu)
    target_sources(voc_ct2_gpu PRIVATE "${CMAKE_CURRENT_LIST_DIR}/gpu_abi/ctranslate2.cpp")
    target_link_libraries(voc_ct2_gpu PRIVATE voc_ct2_whisper_cuda voc_whisper_modules)
endif ()
