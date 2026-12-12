include(codec/wav.cmake)

add_library(voc_audio STATIC
    analysis/spectrum.cpp
    analysis/speech_islands.cpp
    buffer/audio_clip.cpp
    codec/audio_source.cpp
    codec/media_foundation.cpp
    codec/wav_io.cpp
    playback/preview.cpp
    devices/wasapi_audio.cpp
    devices/portaudio_audio.cpp
    resample/soxr_resampler.cpp)
voc_configure_msvc(voc_audio)
target_link_libraries(voc_audio PUBLIC voc_foundation voc_wav mfplat mfreadwrite mfuuid ole32 propsys winmm uuid avrt)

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
    codec/media_foundation.ixx codec/ffmpeg.ixx analysis/spectrum.ixx resample/soxr_resampler.ixx devices/devices.ixx
    buffer/audio_clip.ixx codec/codec_api.ixx playback/preview.ixx)
target_compile_definitions(voc_audio PUBLIC UNICODE _UNICODE)
target_sources(voc_audio PRIVATE analysis/peaks.cpp playback/playback.cpp)
target_link_libraries(voc_audio PRIVATE voc_tasks)

add_library(voc_audio_torch STATIC analysis/energy.cpp resample/tensor.cpp)
voc_configure_msvc(voc_audio_torch)
target_sources(voc_audio_torch PUBLIC FILE_SET CXX_MODULES BASE_DIRS . FILES analysis/energy.ixx resample/tensor.ixx)
target_link_libraries(voc_audio_torch PUBLIC voc_torch)
