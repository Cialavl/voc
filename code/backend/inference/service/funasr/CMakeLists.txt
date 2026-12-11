# Keep the static GGML used by these models isolated from whisper.cpp's SDK.
add_library(voc_funasr_native SHARED native.cpp funasr.def)
target_sources(voc_funasr_native PUBLIC FILE_SET CXX_MODULES FILES native_api.ixx)
target_link_libraries(voc_funasr_native PRIVATE voc_funasr_models voc_fsmn_vad )
set_target_properties(voc_funasr_native PROPERTIES OUTPUT_NAME voc_funasr_cpu
    RUNTIME_OUTPUT_DIRECTORY "$<1:${VOC_BIN_DIR}>")

target_link_libraries(voc_funasr_native
    PRIVATE voc_funasr_modules)
