set(WHISPER_ROOT "${CPP_LIBS_ROOT}/whispercpp" CACHE PATH "whisper.cpp 静态 SDK")
# Whisper and llama.cpp use the same GGML ABI and a single registry per binary.
foreach (header ggml.h ggml-backend.h ggml-alloc.h ggml-cpu.h gguf.h)
    file(SHA256 "${VOC_LLAMA_ROOT}/include/${header}" llama_hash)
    file(SHA256 "${WHISPER_ROOT}/include/${header}" whisper_hash)
    if (NOT llama_hash STREQUAL whisper_hash)
        message(FATAL_ERROR "Whisper and llama.cpp require matching GGML headers (${header})")
    endif ()
endforeach ()

voc_library(voc_whisper_ggml session.cpp)
target_sources(voc_whisper_ggml PUBLIC FILE_SET CXX_MODULES FILES session.ixx)
target_include_directories(voc_whisper_ggml SYSTEM PRIVATE "${WHISPER_ROOT}/include" "${WHISPER_ROOT}/include/ggml")
target_link_libraries(voc_whisper_ggml PUBLIC voc_whisper_modules PRIVATE "${WHISPER_ROOT}/lib/whisper.lib")

add_library(voc_whisper_ggml_cpu INTERFACE)
target_link_libraries(voc_whisper_ggml_cpu INTERFACE voc_whisper_ggml "$<LINK_ONLY:voc_ggml_cpu_runtime>")
if (voc_ggml_gpu IN_LIST voc_gpu_targets)
    add_library(voc_whisper_ggml_cuda INTERFACE)
    target_link_libraries(voc_whisper_ggml_cuda INTERFACE voc_whisper_ggml
        "${WHISPER_ROOT}/lib/ggml.lib" "${WHISPER_ROOT}/lib/ggml-base.lib"
        "${WHISPER_ROOT}/lib/ggml-cpu.lib" "${WHISPER_ROOT}/lib/ggml-cuda.lib"
        CUDA::cudart_static CUDA::cublas CUDA::cublasLt CUDA::cuda_driver)
endif ()
