add_library(voc_ct2_whisper_cpu STATIC native.cpp)
target_link_libraries(voc_ct2_whisper_cpu PRIVATE voc_ct2_cpu voc_whisper_modules)
voc_ct2_sdk_headers(voc_ct2_whisper_cpu "${VOC_CT2_CPU_ROOT}/include")
