if (EXISTS "${CPP_LIBS_ROOT}/whispercpp-multi/lib/ggml-cuda.lib")
    set(_voc_gpu_whisper_default "${CPP_LIBS_ROOT}/whispercpp-multi")
else ()
    set(_voc_gpu_whisper_default "${CPP_LIBS_ROOT}/whispercpp")
endif ()
set(VOC_GPU_WHISPER_ROOT "${_voc_gpu_whisper_default}" CACHE PATH "CUDA 版 whisper.cpp 包")
if (VOC_BUILD_VOC_GPU)
    if (NOT EXISTS "${VOC_GPU_WHISPER_ROOT}/lib/ggml-cuda.lib")
        message(FATAL_ERROR
            "VOC_BUILD_VOC_GPU=ON，但 ${VOC_GPU_WHISPER_ROOT} 不是 CUDA 版 whisper 包"
            "（缺少 lib/ggml-cuda.lib）。用 -DVOC_GPU_WHISPER_ROOT=... 指定。")
    endif ()
    voc_add_gpu_engine(voc_ggml_gpu)
    target_sources(voc_ggml_gpu PRIVATE
        lib/inference/backends/ggml/whisper_session.cpp
        lib/inference/backends/ggml/cuda_device.cpp
        lib/inference/service/whisper/gpu_abi/ggml.cpp)
    target_include_directories(voc_ggml_gpu PRIVATE
        "${VOC_GPU_WHISPER_ROOT}/include"
        "${VOC_GPU_WHISPER_ROOT}/include/ggml"
        "${CUDA_INCLUDE_DIR}")
    target_link_directories(voc_ggml_gpu PRIVATE "${CUDA_LIB_DIR}")
    target_link_libraries(voc_ggml_gpu PRIVATE
        "${VOC_GPU_WHISPER_ROOT}/lib/whisper.lib"
        "${VOC_GPU_WHISPER_ROOT}/lib/ggml.lib"
        "${VOC_GPU_WHISPER_ROOT}/lib/ggml-base.lib"
        "${VOC_GPU_WHISPER_ROOT}/lib/ggml-cpu.lib"
        "${VOC_GPU_WHISPER_ROOT}/lib/ggml-cuda.lib"
        cudart_static.lib cublas.lib cublasLt.lib cuda.lib delayimp.lib)
    target_compile_definitions(voc_ggml_gpu PRIVATE VOC_GPU_BUILD=1 VOC_GPU_HAS_WHISPER=1)
    target_link_options(voc_ggml_gpu PRIVATE /DELAYLOAD:cublas64_13.dll /DELAYLOAD:cublasLt64_13.dll /IGNORE:4199)
endif ()
