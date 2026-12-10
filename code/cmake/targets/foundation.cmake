# ---- 基础库：路径 / 文本 / 配置 / WAV（GUI 与工具共用）----
# 必须在 lib/inference/models/gsv/common 之前定义：gsv_gpu.dll 要链 voc_core（gsv_model_fetch.cpp 用到 voc::utf8_to_wide）。
function(voc_library name)
    add_library(${name} STATIC ${ARGN})
    target_include_directories(${name} PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
    target_compile_options(${name} PRIVATE ${VOC_COMPILE_OPTIONS})
    target_compile_definitions(${name} PUBLIC UNICODE _UNICODE)
endfunction()

voc_library(voc_foundation
    lib/foundation/paths/fsutil.cpp
    lib/foundation/text/text.cpp
    lib/foundation/text/similarity.cpp
    lib/foundation/text/text_blocks.cpp)
add_library(voc_core ALIAS voc_foundation)

voc_library(voc_model_files lib/workflows/assets/models/asr_download.cpp)
target_link_libraries(voc_model_files PUBLIC voc_foundation PRIVATE winhttp bcrypt)

voc_library(voc_audio
    lib/audio/analysis/spectrum.cpp
    lib/audio/buffer/audio_clip.cpp
    lib/audio/codec/audio_source.cpp
    lib/audio/codec/wav_io.cpp
    lib/audio/playback/preview.cpp
    lib/audio/devices/wasapi_audio.cpp
    lib/audio/devices/portaudio_audio.cpp
    lib/audio/resample/soxr_resampler.cpp)
target_link_libraries(voc_audio PUBLIC voc_foundation mfplat mfreadwrite mfuuid ole32 propsys winmm uuid avrt)

set(VOC_SOXR_ROOT "${CPP_LIBS_ROOT}/libsoxr" CACHE PATH "Static /MT libsoxr SDK")
if (EXISTS "${VOC_SOXR_ROOT}/include/soxr.h" AND EXISTS "${VOC_SOXR_ROOT}/lib/soxr.lib")
    target_compile_definitions(voc_audio PRIVATE VOC_AUDIO_WITH_SOXR)
    target_include_directories(voc_audio PRIVATE "${VOC_SOXR_ROOT}/include")
    target_link_libraries(voc_audio PRIVATE
        "${VOC_SOXR_ROOT}/lib/soxr.lib"
        "${VOC_SOXR_ROOT}/lib/libiomp5md.lib")
    # Use the Intel runtime already shared by voc's audio and model libraries.
    target_link_options(voc_audio INTERFACE /NODEFAULTLIB:LIBOMP)
endif ()

voc_library(voc_tasks lib/tasks/tasks.cpp)
get_filename_component(_msvc_modules "${CMAKE_CXX_COMPILER}/../../../../modules" ABSOLUTE)
# Build one standard-library IFC for the complete MSVC target graph.
voc_library(voc_std)
target_sources(voc_std PUBLIC FILE_SET CXX_MODULES BASE_DIRS "${_msvc_modules}"
    FILES "${_msvc_modules}/std.ixx")
function(voc_modules target folder interface)
    target_sources(${target} PRIVATE FILE_SET CXX_MODULES BASE_DIRS ${folder}
        FILES "${folder}/${interface}.ixx")
    target_link_libraries(${target} PRIVATE voc_std)
    set_target_properties(${target} PROPERTIES CXX_SCAN_FOR_MODULES ON)
endfunction()
voc_modules(voc_tasks lib/tasks executor)
voc_modules(voc_audio lib/audio/analysis waveform)
target_sources(voc_audio PRIVATE lib/audio/analysis/peaks.cpp lib/audio/playback/playback.cpp)
target_link_libraries(voc_audio PRIVATE voc_tasks)

voc_library(voc_backends lib/inference/service/gsv/detail/gsv_gpu_client.cpp lib/inference/service/detail/runtime_library.cpp)
target_link_libraries(voc_backends PUBLIC voc_foundation)
target_include_directories(voc_backends PUBLIC lib/inference/models/gsv/common/include)
