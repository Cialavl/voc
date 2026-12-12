set(_VOC_CT2_STATIC_DEFAULT "")
if (EXISTS "${CPP_LIBS_ROOT}/ctranslate2-4.9.1-static-openblas/lib/ctranslate2.lib")
    set(_VOC_CT2_STATIC_DEFAULT ON)
endif ()
option(VOC_CT2_STATIC "将 CUDA 版 CTranslate2 SDK 静态链接进 voc_ct2_gpu.dll" ${_VOC_CT2_STATIC_DEFAULT})
set(VOC_CT2_STATIC_ROOT "${CPP_LIBS_ROOT}/ctranslate2-4.9.1-static-openblas" CACHE PATH
    "CTranslate2 static SDK (ctranslate2.lib + cpu_features.lib + headers)")
set(VOC_CT2_MKL_LIB_DIR "C:/Program Files (x86)/Intel/oneAPI/mkl/latest/lib" CACHE PATH "Intel oneMKL static lib directory")
set(VOC_CT2_IOMP_LIB "C:/Program Files (x86)/Intel/oneAPI/compiler/latest/lib/libiomp5md.lib" CACHE FILEPATH "Intel OpenMP import library")
set(VOC_CT2_RUNTIME_ROOT "${CPP_LIBS_ROOT}/ctranslate2-4.9.1" CACHE PATH
    "Shared CT2 SDK tree used for runtime CUDA/OpenMP DLLs")

set(_VOC_CT2_DEFAULT "")
if (EXISTS "${CPP_LIBS_ROOT}/ctranslate2-4.9.1/include/ctranslate2/models/whisper.h"
    AND EXISTS "${CPP_LIBS_ROOT}/ctranslate2-4.9.1/lib/ctranslate2.lib"
    AND EXISTS "${CPP_LIBS_ROOT}/ctranslate2-4.9.1/bin/ctranslate2.dll")
    set(_VOC_CT2_DEFAULT "${CPP_LIBS_ROOT}/ctranslate2-4.9.1")
endif ()
set(VOC_CT2_ROOT "${_VOC_CT2_DEFAULT}" CACHE PATH "CTranslate2 shared SDK (dynamic fallback)")

if (VOC_BUILD_VOC_CT2)
    if (NOT VOC_CT2_STATIC AND NOT VOC_CT2_ROOT)
        message(FATAL_ERROR "启用 CTranslate2 CUDA 时需要对应的静态或共享 SDK")
    endif ()
    add_library(voc_ct2_cuda_runtime STATIC model.cpp)
    voc_configure_msvc(voc_ct2_cuda_runtime)
    target_sources(voc_ct2_cuda_runtime PUBLIC FILE_SET CXX_MODULES FILES model.ixx)
    target_compile_definitions(voc_ct2_cuda_runtime PRIVATE VOC_CT2_LEGACY_MKL_COMPAT)
    include("${CMAKE_CURRENT_LIST_DIR}/sdk_headers.cmake")
    if (VOC_CT2_STATIC)
        if (NOT EXISTS "${VOC_CT2_STATIC_ROOT}/lib/ctranslate2.lib")
            message(FATAL_ERROR "缺少静态 CTranslate2 SDK：${VOC_CT2_STATIC_ROOT}")
        endif ()
        voc_ct2_sdk_headers(voc_ct2_cuda_runtime "${VOC_CT2_STATIC_ROOT}/include")
        target_link_libraries(voc_ct2_cuda_runtime PUBLIC
            "${VOC_CT2_STATIC_ROOT}/lib/ctranslate2.lib"
            "${VOC_CT2_STATIC_ROOT}/lib/cpu_features.lib"
            "${VOC_CT2_IOMP_LIB}"
            "${OPENBLAS_ROOT}/lib/openblas.lib"
            "${CUDA_LIB_DIR}/cudart_static.lib"
            "${CUDA_LIB_DIR}/cublas.lib"
            "${CUDA_LIB_DIR}/cublasLt.lib"
            "${CUDA_LIB_DIR}/cudadevrt.lib"
            delayimp.lib)
        target_link_options(voc_ct2_cuda_runtime INTERFACE
            /NODEFAULTLIB:LIBOMP
            /DELAYLOAD:cublas64_13.dll /DELAYLOAD:cublasLt64_13.dll
            /IGNORE:4199 /STACK:16777216)
    elseif (VOC_CT2_ROOT)
        find_library(VOC_CT2_IMPORT NAMES ctranslate2 PATHS "${VOC_CT2_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)
        voc_ct2_sdk_headers(voc_ct2_cuda_runtime "${VOC_CT2_ROOT}/include")
        target_link_libraries(voc_ct2_cuda_runtime PUBLIC "${VOC_CT2_IMPORT}")
    endif ()
endif ()
