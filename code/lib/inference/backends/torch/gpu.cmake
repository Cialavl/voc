if (VOC_BUILD_GSV_GPU OR VOC_BUILD_RVC_GPU OR VOC_BUILD_RVC_REALTIME_GPU OR VOC_BUILD_RVC_TRAIN_GPU)
    voc_add_gpu_engine(voc_torch_gpu)
    include(cmake/targets/rvc_gpu.cmake)
endif ()

if (VOC_BUILD_GSV_GPU)
    set(gsv_gpu_model_dir "lib/inference/models/gsv/common")
    target_sources(voc_torch_gpu PRIVATE
        lib/inference/service/gsv/gpu_abi/synthesis.cpp
        lib/inference/service/wav2vec2/gpu_abi/ctc.cpp
        lib/training/synthesis/gsv/gpu_abi/training.cpp)
    target_include_directories(voc_torch_gpu PRIVATE
        "${gsv_gpu_model_dir}/src" "${gsv_gpu_model_dir}/include" "${CUDA_INCLUDE_DIR}")
    target_compile_definitions(voc_torch_gpu PRIVATE gsv_gpu_EXPORTS VOC_GPU_HAS_GSV=1)
    target_link_libraries(voc_torch_gpu PRIVATE gsv_engine_cuda gsv_training_cuda voc_foundation)
endif ()

if (VOC_BUILD_GSV_GPU OR VOC_BUILD_RVC_GPU OR VOC_BUILD_RVC_REALTIME_GPU OR VOC_BUILD_RVC_TRAIN_GPU)
    target_sources(voc_torch_gpu PRIVATE
        lib/inference/models/longcat/longcat_3.5b/src/detail/link_stubs.cpp)
    target_link_libraries(voc_torch_gpu PRIVATE voc_torch cudart_static.lib)
    target_link_options(voc_torch_gpu PRIVATE
        /STACK:16777216
        /WHOLEARCHIVE:torch.lib /WHOLEARCHIVE:torch_cpu.lib /WHOLEARCHIVE:c10.lib
        /WHOLEARCHIVE:torch_cuda.lib /WHOLEARCHIVE:c10_cuda.lib
        /DELAYLOAD:cublas64_13.dll /DELAYLOAD:cublasLt64_13.dll
        /DELAYLOAD:cudnn64_9.dll /DELAYLOAD:cufft64_12.dll
        /DELAYLOAD:cusparse64_12.dll /DELAYLOAD:cusolver64_12.dll
        /DELAYLOAD:nvrtc64_130_0.dll /IGNORE:4199)
endif ()
