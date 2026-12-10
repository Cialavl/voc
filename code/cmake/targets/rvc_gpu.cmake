if (VOC_BUILD_RVC_GPU AND RVC_WITH_CUDA AND TARGET rvc::engine)
    target_sources(voc_torch_gpu PRIVATE
        lib/inference/service/rvc/conversion_session.cpp
        lib/inference/service/rvc/gpu_abi/conversion.cpp)
    target_compile_definitions(voc_torch_gpu PRIVATE VOC_GPU_HAS_RVC=1)
    target_link_libraries(voc_torch_gpu PRIVATE voc_audio rvc::engine)
endif ()

if (VOC_BUILD_RVC_REALTIME_GPU AND RVC_WITH_CUDA AND TARGET rvc::engine)
    target_sources(voc_torch_gpu PRIVATE
        lib/inference/service/rvc/realtime_session.cpp
        lib/inference/service/rvc/gpu_abi/realtime.cpp)
    target_compile_definitions(voc_torch_gpu PRIVATE VOC_RVC_REALTIME_GPU_MODULE=1 VOC_GPU_HAS_RVC_REALTIME=1)
    target_link_libraries(voc_torch_gpu PRIVATE voc_audio rvc::engine
        ole32 uuid winmm avrt propsys)
endif ()

if (VOC_BUILD_RVC_TRAIN_GPU AND RVC_WITH_CUDA AND TARGET rvc_train)
    target_sources(voc_torch_gpu PRIVATE
        lib/training/conversion/rvc/training_session.cpp
        lib/training/conversion/rvc/gpu_abi/training.cpp)
    target_compile_definitions(voc_torch_gpu PRIVATE VOC_GPU_HAS_RVC_TRAINING=1)
    target_link_libraries(voc_torch_gpu PRIVATE voc_audio rvc_train
        "${CPP_LIBS_ROOT}/Boost/lib/libboost_json-vc145-mt-s-x64-1_91.lib")
endif ()
