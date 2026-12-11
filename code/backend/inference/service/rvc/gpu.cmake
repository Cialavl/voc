if (VOC_BUILD_RVC_GPU AND RVC_WITH_CUDA AND TARGET rvc::engine)
    target_sources(voc_torch_gpu PRIVATE
        "${CMAKE_CURRENT_LIST_DIR}/conversion_session.cpp"
        "${CMAKE_CURRENT_LIST_DIR}/gpu_abi/conversion.cpp"
        "${CMAKE_CURRENT_LIST_DIR}/gpu_abi/separation.cpp")
    target_compile_definitions(voc_torch_gpu PRIVATE VOC_GPU_HAS_RVC=1)
    target_link_libraries(voc_torch_gpu PRIVATE voc_rvc_service_modules voc_audio rvc::engine)
endif ()

if (VOC_BUILD_RVC_REALTIME_GPU AND RVC_WITH_CUDA AND TARGET rvc::engine)
    target_sources(voc_torch_gpu PRIVATE
        "${CMAKE_CURRENT_LIST_DIR}/realtime_session.cpp"
        "${CMAKE_CURRENT_LIST_DIR}/gpu_abi/realtime.cpp")
    target_compile_definitions(voc_torch_gpu PRIVATE VOC_RVC_REALTIME_GPU_MODULE=1 VOC_GPU_HAS_RVC_REALTIME=1)
    target_link_libraries(voc_torch_gpu PRIVATE voc_rvc_service_modules voc_audio rvc::engine
        ole32 uuid winmm avrt propsys)
endif ()
