function(voc_add_whisper_ggml target sdk cuda)
    add_library(${target} STATIC session.cpp)
    target_sources(${target} PUBLIC FILE_SET CXX_MODULES FILES session.ixx)
    target_include_directories(${target} SYSTEM PRIVATE "${sdk}/include" "${sdk}/include/ggml")
    target_link_libraries(${target} PUBLIC voc_whisper_modules PRIVATE
        "${sdk}/lib/whisper.lib"
        "${sdk}/lib/ggml.lib"
        "${sdk}/lib/ggml-base.lib"
        "${sdk}/lib/ggml-cpu.lib")
    if (cuda)
        target_link_directories(${target} INTERFACE "${CUDA_LIB_DIR}")
        target_link_libraries(${target} PRIVATE
            "${sdk}/lib/ggml-cuda.lib"
            "${CUDA_LIB_DIR}/cudart_static.lib" "${CUDA_LIB_DIR}/cublas.lib"
            "${CUDA_LIB_DIR}/cublasLt.lib" "${CUDA_LIB_DIR}/cuda.lib")
    elseif (EXISTS "${sdk}/lib/ggml-cuda.lib")
        target_sources(${target} PRIVATE
            "${PROJECT_SOURCE_DIR}/backend/inference/backends/ggml/cuda_registry_stub.cpp")
        target_link_libraries(${target} PRIVATE voc_ggml_device_modules)
    endif ()
endfunction()

if (NOT VOC_GPU_BUILD_ONLY)
    set(WHISPER_ROOT "${CPP_LIBS_ROOT}/whispercpp" CACHE PATH "whisper.cpp 静态 SDK")
    if (NOT EXISTS "${WHISPER_ROOT}/include/whisper.h" AND EXISTS "${CPP_LIBS_ROOT}/whispercpp-cpu/include/whisper.h")
        set(WHISPER_ROOT "${CPP_LIBS_ROOT}/whispercpp-cpu" CACHE PATH "whisper.cpp CPU 静态 SDK" FORCE)
    endif ()
    option(VOC_WHISPER_CUDA "whisper.cpp 用 CUDA 后端（ON 会让 exe 启动依赖 CUDA DLL）" OFF)
    voc_add_whisper_ggml(voc_whisper_ggml_cpu "${WHISPER_ROOT}" "${VOC_WHISPER_CUDA}")
endif ()

if (VOC_BUILD_VOC_GPU)
    set(whisper_cuda_default "${CPP_LIBS_ROOT}/whispercpp")
    if (EXISTS "${CPP_LIBS_ROOT}/whispercpp-multi/lib/ggml-cuda.lib")
        set(whisper_cuda_default "${CPP_LIBS_ROOT}/whispercpp-multi")
    endif ()
    set(VOC_GPU_WHISPER_ROOT "${whisper_cuda_default}" CACHE PATH "CUDA 版 whisper.cpp 静态 SDK")
    if (NOT EXISTS "${VOC_GPU_WHISPER_ROOT}/lib/ggml-cuda.lib")
        message(FATAL_ERROR "CUDA 版 whisper.cpp SDK 缺少 ggml-cuda.lib，请检查 VOC_GPU_WHISPER_ROOT")
    endif ()
    voc_add_whisper_ggml(voc_whisper_ggml_cuda "${VOC_GPU_WHISPER_ROOT}" ON)
endif ()
