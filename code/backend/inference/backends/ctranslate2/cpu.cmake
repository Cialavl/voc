set(VOC_CT2_CPU_ROOT "${CPP_LIBS_ROOT}/ctranslate2-4.9.1-cpu-static-openblas" CACHE PATH
    "CTranslate2 4.9.1 CPU 静态 SDK（x64 /MT，OpenBLAS 和 Ruy）")
set(ct2_cpu_libraries)
foreach (name IN ITEMS ctranslate2 ruy cpu_features cpuinfo clog)
    list(APPEND ct2_cpu_libraries "${VOC_CT2_CPU_ROOT}/lib/${name}.lib")
endforeach ()

message(STATUS "CTranslate2 CPU: ${VOC_CT2_CPU_ROOT}")
add_library(voc_ct2_cpu STATIC model.cpp)
voc_configure_msvc(voc_ct2_cpu)
target_link_libraries(voc_ct2_cpu PUBLIC voc_ct2_api)
target_link_libraries(voc_ct2_cpu PRIVATE ${ct2_cpu_libraries} "${OPENBLAS_ROOT}/lib/openblas.lib")
include("${CMAKE_CURRENT_LIST_DIR}/sdk_headers.cmake")
voc_ct2_sdk_headers(voc_ct2_cpu "${VOC_CT2_CPU_ROOT}/include")
