# 音频层（原 codec/dependencies.cmake 与 codec/wav.cmake 已合并到此 CMakeLists.txt）。
set(RVC_FFMPEG_ROOT "${CPP_LIBS_ROOT}/ffmpeg-8.1-lgpl-static" CACHE PATH "FFmpeg SDK for audio codecs")

foreach (required IN ITEMS include/libavcodec/avcodec.h include/libavformat/avformat.h
         include/libswresample/swresample.h LICENSE.txt)
    if (NOT EXISTS "${RVC_FFMPEG_ROOT}/${required}")
        message(FATAL_ERROR "需要 FFmpeg 静态 SDK，找不到 ${RVC_FFMPEG_ROOT}/${required}")
    endif ()
endforeach ()
add_library(voc_ffmpeg INTERFACE)
target_include_directories(voc_ffmpeg SYSTEM INTERFACE "${RVC_FFMPEG_ROOT}/include")
foreach (lib IN ITEMS avformat avcodec avutil swresample)
    set(archive "${RVC_FFMPEG_ROOT}/lib/${lib}.lib")
    execute_process(COMMAND "${CMAKE_AR}" /NOLOGO /LIST "${archive}"
        RESULT_VARIABLE archive_result OUTPUT_VARIABLE members ERROR_QUIET)
    if (NOT archive_result EQUAL 0 OR NOT members MATCHES "\\.(o|obj)([\r\n]|$)")
        message(FATAL_ERROR "RVC_FFMPEG_ROOT 需要 Release /MT 静态库：${archive}")
    endif ()
    target_link_libraries(voc_ffmpeg INTERFACE "${archive}")
endforeach ()
target_link_libraries(voc_ffmpeg INTERFACE ws2_32 ole32 user32 bcrypt)

# ---- WAV 静态库（原 codec/wav.cmake；独立 tvlib 构建也会在缺少 voc_wav 时内联同一守卫）----
if (NOT TARGET voc_wav)
    add_library(voc_wav STATIC "${CMAKE_CURRENT_LIST_DIR}/codec/wav.cpp")
    voc_configure_msvc(voc_wav)
    target_sources(voc_wav PUBLIC FILE_SET CXX_MODULES BASE_DIRS "${CMAKE_CURRENT_LIST_DIR}/codec"
        FILES "${CMAKE_CURRENT_LIST_DIR}/codec/wav.ixx")
endif ()

# The application owns FFmpeg. GPU engines use the same host via its C ABI.
add_library(voc_media_client STATIC EXCLUDE_FROM_ALL codec/ffmpeg_client.cpp)
voc_configure_msvc(voc_media_client)
add_library(voc_media_host STATIC codec/ffmpeg_decode.cpp codec/ffmpeg_m4a.cpp)
voc_configure_msvc(voc_media_host)
target_link_libraries(voc_media_host PRIVATE voc_ffmpeg)

add_library(voc_audio STATIC
    analysis/spectrum.cpp
    analysis/speech_islands.cpp
    buffer/audio_clip.cpp
    codec/audio_source.cpp
    codec/ffmpeg.cpp
    codec/wav_io.cpp
    playback/preview.cpp
    devices/wasapi_audio.cpp
    devices/portaudio_audio.cpp
    resample/soxr_resampler.cpp)
voc_configure_msvc(voc_audio)
target_link_libraries(voc_audio PUBLIC voc_foundation voc_wav ole32 propsys winmm uuid avrt)
target_link_libraries(voc_audio INTERFACE
    "$<IF:$<STREQUAL:$<TARGET_PROPERTY:TYPE>,SHARED_LIBRARY>,voc_media_client,voc_media_host>")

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

target_sources(voc_audio PRIVATE FILE_SET CXX_MODULES BASE_DIRS analysis FILES analysis/waveform.ixx)
target_sources(voc_audio PUBLIC FILE_SET audio_api TYPE CXX_MODULES BASE_DIRS . FILES
    analysis/speech_islands.ixx
    codec/ffmpeg.ixx analysis/spectrum.ixx resample/soxr_resampler.ixx devices/devices.ixx
    buffer/audio_clip.ixx codec/codec_api.ixx playback/preview.ixx)
target_compile_definitions(voc_audio PUBLIC UNICODE _UNICODE)
target_sources(voc_audio PRIVATE analysis/peaks.cpp playback/playback.cpp)
target_link_libraries(voc_audio PRIVATE voc_tasks)

# Pure audio-batch contract/helper modules (formerly hosted under models/detail).
# Owned by the audio layer so model engines and services depend on audio, not on models.
voc_library(voc_audio_batch_modules)
target_sources(voc_audio_batch_modules PUBLIC FILE_SET CXX_MODULES BASE_DIRS . FILES
    batch/audio_batch_api.ixx
    batch/audio_batch.ixx
    batch/compat/models_audio_batch.ixx
    batch/compat/models_detail_audio_batch.ixx)
target_compile_definitions(voc_audio_batch_modules PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)

voc_library(voc_audio_energy_api)
target_sources(voc_audio_energy_api PUBLIC FILE_SET CXX_MODULES FILES analysis/energy.ixx)
add_library(voc_audio_torch STATIC analysis/energy.cpp resample/tensor.cpp)
voc_configure_msvc(voc_audio_torch)
target_sources(voc_audio_torch PUBLIC FILE_SET CXX_MODULES FILES resample/tensor.ixx)
target_link_libraries(voc_audio_torch PUBLIC voc_audio_energy_api PRIVATE voc_torch)

# LongCat 音色包参考音载体 profile.pt 的纯项目格式契约（无 Torch/实现）。
# 模型层目标 voc_longcat_profile 实现该模块；工作流只链接本合同，实现由组合根链接。
voc_library(voc_longcat_profile_api)
target_sources(voc_longcat_profile_api PUBLIC FILE_SET CXX_MODULES BASE_DIRS . FILES longcat/profile.ixx)
