# ============================================================================
# GSV engine integrated into voc
# 仅构建 voc 实际使用的四个静态库：
#   gsv_core / gsv_frontend / gsv_engine / gsv_checkpoint_io
# gsv_cpp 原工程不修改；Open JTalk / fastText 仍作为第三方源码/预编译依赖。
# ============================================================================
cmake_minimum_required(VERSION 3.28)

if (NOT TARGET voc_torch)
    message(FATAL_ERROR "GSV integrated: 必须在 voc_torch 定义之后 add_subdirectory(lib/gsv)")
endif ()

set(GSV_COMPILE_OPTIONS
    /utf-8 /permissive- /Zc:preprocessor /EHsc /MP /W3
    /DNOMINMAX /D_USE_MATH_DEFINES /D_CRT_SECURE_NO_WARNINGS
    /D_SILENCE_CXX23_DENORM_DEPRECATION_WARNING /D_SILENCE_ALL_CXX23_DEPRECATION_WARNINGS
    /DBOOST_ALL_NO_LIB)

set(GSV_CHECKPOINT_IO "${CMAKE_CURRENT_SOURCE_DIR}/../rvc")
set(GSV_FRONTEND_DATA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/frontend_data")

if (DEFINED VOC_GSV_DEPS_ROOT AND VOC_GSV_DEPS_ROOT)
    if (NOT DEFINED GSV_OPENJTALK_SOURCE AND
        EXISTS "${VOC_GSV_DEPS_ROOT}/pyopenjtalk-0.4.1/lib/open_jtalk/src/CMakeLists.txt")
        set(GSV_OPENJTALK_SOURCE
            "${VOC_GSV_DEPS_ROOT}/pyopenjtalk-0.4.1/lib/open_jtalk/src"
            CACHE PATH "Open JTalk native frontend source directory")
    endif ()
    if (NOT DEFINED GSV_FASTTEXT_SOURCE AND
        EXISTS "${VOC_GSV_DEPS_ROOT}/fasttext_predict-0.9.2.4/src/fasttext.h")
        set(GSV_FASTTEXT_SOURCE
            "${VOC_GSV_DEPS_ROOT}/fasttext_predict-0.9.2.4"
            CACHE PATH "Native fastText prediction sources")
    endif ()
endif ()

file(GLOB_RECURSE GSV_CORE_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/core/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/model/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/pipeline/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/train/*.cpp")
if (NOT GSV_CORE_SOURCES)
    message(FATAL_ERROR "GSV integrated: no core/model/pipeline/train sources")
endif ()

add_library(gsv_checkpoint_io STATIC
    "${GSV_CHECKPOINT_IO}/src/io/checkpoint.cpp"
    "${GSV_CHECKPOINT_IO}/src/io/checkpoint_writer.cpp"
    "${GSV_CHECKPOINT_IO}/src/io/detail/pickle_reader.cpp"
    "${GSV_CHECKPOINT_IO}/src/io/value.cpp"
    "${GSV_CHECKPOINT_IO}/src/train/tensorboard_events.cpp"
    "${GSV_CHECKPOINT_IO}/src/train/replica_group.cpp")
target_include_directories(gsv_checkpoint_io PUBLIC
    "${GSV_CHECKPOINT_IO}/include")
target_include_directories(gsv_checkpoint_io PRIVATE
    "${GSV_CHECKPOINT_IO}/src")
target_compile_options(gsv_checkpoint_io PRIVATE ${GSV_COMPILE_OPTIONS})
target_compile_definitions(gsv_checkpoint_io PUBLIC UNICODE _UNICODE)
target_link_libraries(gsv_checkpoint_io PUBLIC voc_torch)

add_library(gsv_core STATIC ${GSV_CORE_SOURCES})
target_sources(gsv_core PRIVATE
    "${GSV_CHECKPOINT_IO}/src/models/roformer.cpp"
    "${GSV_CHECKPOINT_IO}/src/models/bandit.cpp"
    "${GSV_CHECKPOINT_IO}/src/models/htdemucs.cpp"
    "${GSV_CHECKPOINT_IO}/src/models/hyperace.cpp"
    "${GSV_CHECKPOINT_IO}/src/models/scnet.cpp"
    "${GSV_CHECKPOINT_IO}/src/models/apollo.cpp")
target_include_directories(gsv_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_include_directories(gsv_core PRIVATE
    "${GSV_CHECKPOINT_IO}/src/train"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime/include")
target_compile_options(gsv_core PRIVATE ${GSV_COMPILE_OPTIONS})
target_compile_definitions(gsv_core PUBLIC UNICODE _UNICODE)
target_link_libraries(gsv_core PUBLIC voc_torch)
target_link_libraries(gsv_core PRIVATE gsv_checkpoint_io
    "${CPP_LIBS_ROOT}/Boost/lib/libboost_json-vc145-mt-s-x64-1_91.lib")

file(GLOB_RECURSE GSV_FRONTEND_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/frontend/*.cpp")
if (NOT GSV_FRONTEND_SOURCES)
    message(FATAL_ERROR "GSV integrated: no frontend sources")
endif ()

add_library(gsv_frontend STATIC ${GSV_FRONTEND_SOURCES})
set(GSV_JYUTPING_TRIE "${CMAKE_CURRENT_SOURCE_DIR}/third_party/tojyutping/trie.txt")
set(GSV_JYUTPING_HEADER "${CMAKE_CURRENT_BINARY_DIR}/jyutping_trie.inc")
add_custom_command(OUTPUT "${GSV_JYUTPING_HEADER}"
    COMMAND "${CMAKE_COMMAND}" "-DINPUT=${GSV_JYUTPING_TRIE}" "-DOUTPUT=${GSV_JYUTPING_HEADER}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_bytes.cmake"
    DEPENDS "${GSV_JYUTPING_TRIE}" "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_bytes.cmake"
    VERBATIM)
target_sources(gsv_frontend PRIVATE "${GSV_JYUTPING_HEADER}")
foreach (resource IN ITEMS table.csv idioms.txt)
    set(source "${CMAKE_CURRENT_SOURCE_DIR}/third_party/g2pk2/${resource}")
    set(header "${CMAKE_CURRENT_BINARY_DIR}/ko_${resource}.inc")
    add_custom_command(OUTPUT "${header}"
        COMMAND "${CMAKE_COMMAND}" "-DINPUT=${source}" "-DOUTPUT=${header}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_bytes.cmake"
        DEPENDS "${source}" "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_bytes.cmake"
        VERBATIM)
    target_sources(gsv_frontend PRIVATE "${header}")
endforeach ()
target_include_directories(gsv_frontend PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_include_directories(gsv_frontend PRIVATE
    "${GSV_FRONTEND_DATA_DIR}" "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_options(gsv_frontend PRIVATE ${GSV_COMPILE_OPTIONS})
target_compile_definitions(gsv_frontend PUBLIC UNICODE _UNICODE)
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/open_jtalk.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/fasttext.cmake")
if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime/include/onnxruntime_c_api.h")
    target_sources(gsv_frontend PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/../../src/tools/vocsp/asr_download.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/../../src/tools/vocsp/gsv_model_fetch.cpp")
    target_include_directories(gsv_frontend PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/../../src")
    target_link_libraries(gsv_frontend PUBLIC winhttp bcrypt)
    target_compile_definitions(gsv_frontend PRIVATE GSV_WITH_G2PW=1)
endif ()
target_link_libraries(gsv_core PUBLIC gsv_frontend)

file(GLOB GSV_API_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/api/*.cpp")
list(REMOVE_ITEM GSV_API_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/src/api/gpu_dll.cpp")
add_library(gsv_engine STATIC ${GSV_API_SOURCES})
target_include_directories(gsv_engine PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(gsv_engine PUBLIC gsv_core gsv_frontend)
target_compile_options(gsv_engine PRIVATE ${GSV_COMPILE_OPTIONS})
target_compile_definitions(gsv_engine PUBLIC UNICODE _UNICODE)


# ---- GSV training audio backend: 32k mono downmix + soxr decimate ----
# prepare_dataset loads media/gsv_hubert_audio.dll at runtime.  This DLL links
# the static /MT libsoxr and the Intel OpenMP runtime; no FFmpeg dependency.
set(VOC_SOXR_ROOT "${CPP_LIBS_ROOT}/libsoxr" CACHE PATH
    "Static libsoxr SDK (/MT + Intel OpenMP)")
if (EXISTS "${VOC_SOXR_ROOT}/include/soxr.h" AND EXISTS "${VOC_SOXR_ROOT}/lib/soxr.lib")
    add_library(gsv_hubert_audio SHARED src/media/hubert_audio.cpp)
    set(GSV_HUBERT_AUDIO_OUT "${VOC_OUTPUT_ROOT}/bin/media")
    target_include_directories(gsv_hubert_audio PRIVATE "${VOC_SOXR_ROOT}/include")
    target_link_libraries(gsv_hubert_audio PRIVATE
        "${VOC_SOXR_ROOT}/lib/soxr.lib"
        "${VOC_SOXR_ROOT}/lib/libiomp5md.lib")
    target_link_options(gsv_hubert_audio PRIVATE /NODEFAULTLIB:LIBOMP)
    target_compile_options(gsv_hubert_audio PRIVATE ${GSV_COMPILE_OPTIONS})
    set_target_properties(gsv_hubert_audio PROPERTIES
        MSVC_RUNTIME_LIBRARY "MultiThreaded"
        RUNTIME_OUTPUT_DIRECTORY "${GSV_HUBERT_AUDIO_OUT}"
        RUNTIME_OUTPUT_DIRECTORY_RELEASE "${GSV_HUBERT_AUDIO_OUT}"
        RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${GSV_HUBERT_AUDIO_OUT}")
    add_custom_command(TARGET gsv_hubert_audio POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory "${GSV_HUBERT_AUDIO_OUT}"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${VOC_SOXR_ROOT}/bin/libiomp5md.dll" "${GSV_HUBERT_AUDIO_OUT}/libiomp5md.dll")
    message(STATUS "gsv_hubert_audio: soxr static /MT + Intel OpenMP → ${GSV_HUBERT_AUDIO_OUT}")
else ()
    message(STATUS "gsv_hubert_audio: 未找到静态 libsoxr（${VOC_SOXR_ROOT}），保留训练内部回退")
endif ()

message(STATUS "GSV integrated: core=${GSV_CORE_SOURCES}; frontend=${GSV_FRONTEND_SOURCES}; api=${GSV_API_SOURCES}")
