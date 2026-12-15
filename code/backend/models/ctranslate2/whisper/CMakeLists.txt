# CTranslate2 Whisper 适配（voc_ct2_sdk_headers 定义于 backend/inference/backends/ctranslate2/CMakeLists.txt）。
voc_library(voc_ct2_whisper_cpu native.cpp)
target_link_libraries(voc_ct2_whisper_cpu PRIVATE voc_ct2_cpu voc_whisper_modules)
voc_ct2_sdk_headers(voc_ct2_whisper_cpu "${VOC_CT2_CPU_ROOT}/include")

if (TARGET voc_ct2_cuda_runtime)
    voc_library(voc_ct2_whisper_cuda native.cpp)
    target_link_libraries(voc_ct2_whisper_cuda PRIVATE voc_ct2_cuda_runtime voc_whisper_modules)
    voc_ct2_sdk_headers(voc_ct2_whisper_cuda "${VOC_CT2_STATIC_ROOT}/include")
endif ()
