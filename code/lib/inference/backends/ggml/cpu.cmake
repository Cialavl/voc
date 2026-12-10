# GGML SDK and static Whisper engine.
set(WHISPER_ROOT "${CPP_LIBS_ROOT}/whispercpp" CACHE PATH "whisper.cpp 静态包")
if (NOT EXISTS "${WHISPER_ROOT}/include/whisper.h" AND EXISTS "${CPP_LIBS_ROOT}/whispercpp-cpu/include/whisper.h")
    set(WHISPER_ROOT "${CPP_LIBS_ROOT}/whispercpp-cpu" CACHE PATH "whisper.cpp 静态包（CPU）" FORCE)
endif ()
option(VOC_WHISPER_CUDA "whisper.cpp 用 CUDA 后端（ON 会让 exe 启动依赖 CUDA DLL）" OFF)
set(_whisper_is_cuda_pkg FALSE)
if (EXISTS "${WHISPER_ROOT}/lib/ggml-cuda.lib")
    set(_whisper_is_cuda_pkg TRUE)
endif ()
add_library(voc_whisper INTERFACE)
target_include_directories(voc_whisper SYSTEM INTERFACE
    "${WHISPER_ROOT}/include"
    "${WHISPER_ROOT}/include/ggml")
target_link_libraries(voc_whisper INTERFACE
    "${WHISPER_ROOT}/lib/whisper.lib"
    "${WHISPER_ROOT}/lib/ggml.lib"
    "${WHISPER_ROOT}/lib/ggml-base.lib"
    "${WHISPER_ROOT}/lib/ggml-cpu.lib")
if (VOC_WHISPER_CUDA)
    target_link_libraries(voc_whisper INTERFACE
        "${WHISPER_ROOT}/lib/ggml-cuda.lib" cudart_static.lib cublas.lib cublasLt.lib cuda.lib)
endif ()

voc_library(voc_ggml_cpu lib/inference/backends/ggml/whisper_session.cpp)
target_link_libraries(voc_ggml_cpu PRIVATE voc_foundation voc_whisper)
if (_whisper_is_cuda_pkg AND NOT VOC_WHISPER_CUDA)
    target_sources(voc_ggml_cpu PRIVATE lib/inference/backends/ggml/whisper_cuda_stub.cpp)
endif ()
