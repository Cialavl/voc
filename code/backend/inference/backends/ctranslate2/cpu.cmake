option(VOC_BUILD_CT2_CPU "链接本地 CPU CTranslate2 静态后端" ON)
if (NOT VOC_BUILD_CT2_CPU)
    return()
endif ()

set(VOC_CT2_CPU_ROOT "${CPP_LIBS_ROOT}/ctranslate2-4.9.1-cpu-static-openblas" CACHE PATH
    "CTranslate2 4.9.1 CPU 静态 SDK（x64 /MT，OpenBLAS 和 Ruy）")
set(ct2_cpu_libraries)
foreach (name IN ITEMS ctranslate2 ruy cpu_features cpuinfo clog)
    list(APPEND ct2_cpu_libraries "${VOC_CT2_CPU_ROOT}/lib/${name}.lib")
endforeach ()
if (NOT EXISTS "${OPENBLAS_ROOT}/lib/openblas.lib")
    message(FATAL_ERROR "缺少 OpenBLAS：${OPENBLAS_ROOT}/lib/openblas.lib")
endif ()
foreach (file IN ITEMS "${VOC_CT2_CPU_ROOT}/include/ctranslate2/models/whisper.h"
                       "${VOC_CT2_CPU_ROOT}/include/ctranslate2/layers/attention_layer.h"
                       ${ct2_cpu_libraries})
    if (NOT EXISTS "${file}")
        include("${CMAKE_CURRENT_LIST_DIR}/install_cpu.cmake")
        voc_install_ct2_cpu()
        break()
    endif ()
endforeach ()

message(STATUS "CTranslate2 CPU: ${VOC_CT2_CPU_ROOT}")
add_library(voc_ct2_cpu STATIC model.cpp)
target_sources(voc_ct2_cpu PUBLIC FILE_SET CXX_MODULES FILES model.ixx)
target_link_libraries(voc_ct2_cpu PRIVATE ${ct2_cpu_libraries} "${OPENBLAS_ROOT}/lib/openblas.lib")
include("${CMAKE_CURRENT_LIST_DIR}/sdk_headers.cmake")
voc_ct2_sdk_headers(voc_ct2_cpu "${VOC_CT2_CPU_ROOT}/include")

add_subdirectory("${PROJECT_SOURCE_DIR}/backend/inference/models/whisper/ctranslate2"
    "${CMAKE_CURRENT_BINARY_DIR}/whisper_model")
