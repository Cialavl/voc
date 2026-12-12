add_library(voc_funasr_api STATIC)
voc_configure_msvc(voc_funasr_api)
target_sources(voc_funasr_api PUBLIC FILE_SET CXX_MODULES FILES native_api.ixx)
set(funasr_deps voc_funasr_api voc_funasr_models voc_fsmn_vad voc_funasr_modules)

if (NOT VOC_GPU_BUILD_ONLY)
    add_library(voc_funasr_native STATIC native.cpp)
    voc_configure_msvc(voc_funasr_native)
    target_link_libraries(voc_funasr_native PRIVATE ${funasr_deps} voc_ggml_cpu_runtime)
    set_target_properties(voc_funasr_native PROPERTIES OUTPUT_NAME voc_funasr_cpu
        ARCHIVE_OUTPUT_DIRECTORY "$<1:${VOC_ARTIFACT_DIR}/lib>")
endif ()

if (TARGET voc_ggml_gpu)
    target_sources(voc_ggml_gpu PRIVATE native.cpp)
    target_compile_definitions(voc_ggml_gpu PRIVATE VOC_GPU_HAS_FUNASR=1)
    target_link_libraries(voc_ggml_gpu PRIVATE ${funasr_deps})
endif ()
