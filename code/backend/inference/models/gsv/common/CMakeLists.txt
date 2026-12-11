# ============================================================================
# GSV engine integrated into voc
# 构建合成引擎使用的静态库：
#   gsv_core / gsv_frontend / gsv_engine / gsv_checkpoint_io
# gsv_cpp 原工程不修改；Open JTalk / fastText 仍作为第三方源码/预编译依赖。
#
# VOC_BUILD_GSV_GPU=ON 时用同一套源码再编一份 *_cuda 静态库（定义 GSV_WITH_CUDA），
# 只用于产出运行时模块 gsv_gpu.dll；主 exe 始终链接 CPU 版，不引入 CUDA 启动依赖。
# ============================================================================
cmake_minimum_required(VERSION 4.5)

if (NOT TARGET voc_torch)
    message(FATAL_ERROR "GSV integrated: 必须在 voc_torch 定义之后 add_subdirectory(backend/inference/models/gsv/common)")
endif ()


get_filename_component(_GSV_ROOT_DEFAULT "${PROJECT_SOURCE_DIR}/../../voc/gsv_cpp" ABSOLUTE)
set(GSV_ROOT "${_GSV_ROOT_DEFAULT}" CACHE PATH "gsv_cpp 工程根（运行期模型兼容路径；源码不从这里编）")
set(VOC_GSV_DEPS_ROOT "" CACHE PATH "Open JTalk / fastText 第三方源码根（例如 <deps>/src）")

set(GSV_CHECKPOINT_IO "${CMAKE_CURRENT_SOURCE_DIR}/../../rvc/common")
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

if (TARGET SndFile::sndfile)
    set_property(SOURCE src/core/audio_decode.cpp APPEND PROPERTY COMPILE_DEFINITIONS GSV_HAVE_SNDFILE)
    set_property(SOURCE src/core/audio_decode.cpp APPEND PROPERTY INCLUDE_DIRECTORIES "${GSV_SNDFILE_ROOT}/include")
endif ()

file(GLOB_RECURSE GSV_CORE_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/core/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/model/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/pipeline/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/acoustic/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/t2s/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/reference_audio/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/text_features/*.cpp")
if (NOT GSV_CORE_SOURCES)
    message(FATAL_ERROR "GSV integrated: no core/model/pipeline sources")
endif ()

get_filename_component(_GSV_ROOT_DEFAULT "${PROJECT_SOURCE_DIR}/../../voc/gsv_cpp" ABSOLUTE)
set(GSV_ROOT "${_GSV_ROOT_DEFAULT}" CACHE PATH "gsv_cpp 工程根（运行期模型兼容路径；源码不从这里编）")
set(VOC_GSV_DEPS_ROOT "" CACHE PATH "Open JTalk / fastText 第三方源码根（例如 <deps>/src）")

set(GSV_CHECKPOINT_IO_SOURCES
    "${GSV_CHECKPOINT_IO}/src/io/checkpoint.cpp"
    "${GSV_CHECKPOINT_IO}/src/io/checkpoint_writer.cpp"
    "${GSV_CHECKPOINT_IO}/src/io/detail/pickle_reader.cpp"
    "${GSV_CHECKPOINT_IO}/src/io/value.cpp")
get_filename_component(_GSV_ROOT_DEFAULT "${PROJECT_SOURCE_DIR}/../../voc/gsv_cpp" ABSOLUTE)
set(GSV_ROOT "${_GSV_ROOT_DEFAULT}" CACHE PATH "gsv_cpp 工程根（运行期模型兼容路径；源码不从这里编）")
set(VOC_GSV_DEPS_ROOT "" CACHE PATH "Open JTalk / fastText 第三方源码根（例如 <deps>/src）")

set(GSV_CHECKPOINT_IO_MODEL_SOURCES
    "${PROJECT_SOURCE_DIR}/backend/inference/models/roformer/common/roformer.cpp"
    "${PROJECT_SOURCE_DIR}/backend/inference/models/bandit/common/bandit.cpp"
    "${PROJECT_SOURCE_DIR}/backend/inference/models/demucs/htdemucs/htdemucs.cpp"
    "${PROJECT_SOURCE_DIR}/backend/inference/models/roformer/bs_roformer/hyperace.cpp"
    "${PROJECT_SOURCE_DIR}/backend/inference/models/scnet/scnet.cpp"
    "${PROJECT_SOURCE_DIR}/backend/inference/models/apollo/apollo.cpp")

file(GLOB_RECURSE GSV_FRONTEND_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/frontend/*.cpp")
if (NOT GSV_FRONTEND_SOURCES)
    message(FATAL_ERROR "GSV integrated: no frontend sources")
endif ()

file(GLOB GSV_API_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/api/*.cpp")
if (NOT GSV_API_SOURCES)
    message(FATAL_ERROR "GSV integrated: no api sources")
endif ()

# ---- 内嵌资源头：只生成一次，CPU / CUDA 两份引擎共用同一份生成结果 ----
set(GSV_JYUTPING_TRIE "${CPP_LIBS_ROOT}/tojyutping/data/trie.txt")
set(GSV_JYUTPING_HEADER "${CMAKE_CURRENT_BINARY_DIR}/jyutping_trie.inc")
add_custom_command(OUTPUT "${GSV_JYUTPING_HEADER}"
    COMMAND "${CMAKE_COMMAND}" "-DINPUT=${GSV_JYUTPING_TRIE}" "-DOUTPUT=${GSV_JYUTPING_HEADER}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_bytes.cmake"
    DEPENDS "${GSV_JYUTPING_TRIE}" "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_bytes.cmake"
    VERBATIM)
set(GSV_EMBEDDED_HEADERS "${GSV_JYUTPING_HEADER}")
foreach (resource IN ITEMS table.csv idioms.txt)
    set(source "${CPP_LIBS_ROOT}/g2pk2/data/${resource}")
    set(header "${CMAKE_CURRENT_BINARY_DIR}/ko_${resource}.inc")
    add_custom_command(OUTPUT "${header}"
        COMMAND "${CMAKE_COMMAND}" "-DINPUT=${source}" "-DOUTPUT=${header}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_bytes.cmake"
        DEPENDS "${source}" "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_bytes.cmake"
        VERBATIM)
    list(APPEND GSV_EMBEDDED_HEADERS "${header}")
endforeach ()

# ---- 第三方：Open JTalk / fastText（各建一次，CPU 与 CUDA 变体共用）----
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/open_jtalk.cmake")


# ---- 引擎目标工厂 ----
# suffix = ""      → CPU 版（voc.exe 链接）
# suffix = "_cuda" → CUDA 版（只有 gsv_gpu.dll 链接，定义 GSV_WITH_CUDA）
function(gsv_add_engine suffix with_cuda)
    set(ck   "gsv_checkpoint_io${suffix}")
    set(core "gsv_core${suffix}")
    set(front "gsv_frontend${suffix}")
    set(eng  "gsv_engine${suffix}")

    add_library(${ck} STATIC ${GSV_CHECKPOINT_IO_SOURCES})
    target_include_directories(${ck} PUBLIC
        "${GSV_CHECKPOINT_IO}/include")
    target_include_directories(${ck} PRIVATE
        "${GSV_CHECKPOINT_IO}/src" "${PROJECT_SOURCE_DIR}")
    target_compile_definitions(${ck} PUBLIC UNICODE _UNICODE)
    target_link_libraries(${ck} PUBLIC voc_torch rvc_modules)

    add_library(${core} STATIC ${GSV_CORE_SOURCES})
    target_sources(${core} PUBLIC FILE_SET CXX_MODULES BASE_DIRS src FILES
        src/core/paths.ixx src/core/utf8.ixx src/core/time.ixx src/model/torch_env.ixx)
    target_sources(${core} PUBLIC FILE_SET engine_api TYPE CXX_MODULES FILES gsv.ixx)
    target_sources(${core} PRIVATE ${GSV_CHECKPOINT_IO_MODEL_SOURCES})
    target_include_directories(${core} PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/src" "${PROJECT_SOURCE_DIR}")
    target_include_directories(${core} PRIVATE
        "${GSV_CHECKPOINT_IO}/src/models"
        "${CPP_LIBS_ROOT}/onnxruntime/include")
    target_compile_definitions(${core} PUBLIC UNICODE _UNICODE)
    target_link_libraries(${core} PUBLIC voc_torch rvc_modules)
    target_link_libraries(${core}
        PUBLIC voc_gsv_contracts
        PRIVATE voc_apollo_modules voc_audio voc_audio_torch voc_bandit_modules voc_demucs_modules voc_gsv_frontend_types voc_gsv_modules voc_roformer_modules voc_scnet_modules voc_wav)
    if (TARGET SndFile::sndfile)
        target_link_libraries(${core} PRIVATE SndFile::sndfile)
    endif ()
    target_link_libraries(${core} PRIVATE ${ck} voc_audio voc_torch_script
        "${CPP_LIBS_ROOT}/Boost/lib/libboost_json-vc145-mt-s-x64-1_91.lib")

    add_library(${front} STATIC ${GSV_FRONTEND_SOURCES})
    target_sources(${front} PUBLIC FILE_SET CXX_MODULES BASE_DIRS src/frontend FILES
        src/frontend/frontend.ixx src/frontend/pre_seg.ixx src/frontend/en/en_tokenizer.ixx)
    target_link_libraries(${front}
        PUBLIC voc_gsv_frontend_types
        PRIVATE voc_g2pw_model voc_gsv_modules voc_fasttext_lid176)
    target_sources(${front} PRIVATE ${GSV_EMBEDDED_HEADERS})
    target_include_directories(${front} PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/src" "${PROJECT_SOURCE_DIR}")
    target_include_directories(${front} PRIVATE
        "${GSV_FRONTEND_DATA_DIR}" "${CMAKE_CURRENT_BINARY_DIR}")
    target_compile_definitions(${front} PUBLIC UNICODE _UNICODE)
    gsv_attach_openjtalk(${front})
    target_link_libraries(${core} PUBLIC ${front})

    add_library(${eng} STATIC ${GSV_API_SOURCES})
    target_include_directories(${eng} PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/src" "${PROJECT_SOURCE_DIR}")
    target_link_libraries(${eng} PUBLIC ${core} ${front})
    target_link_libraries(${eng}
        PRIVATE voc_gsv_contracts voc_gsv_modules)
    target_compile_definitions(${eng} PUBLIC UNICODE _UNICODE)

    if (with_cuda)
        target_compile_definitions(${ck} PUBLIC GSV_WITH_CUDA=1)
        target_compile_definitions(${core} PUBLIC GSV_WITH_CUDA=1)
        target_compile_definitions(${front} PUBLIC GSV_WITH_CUDA=1)
        target_compile_definitions(${eng} PUBLIC GSV_WITH_CUDA=1)
        target_include_directories(${ck} PRIVATE "${CUDA_INCLUDE_DIR}")
        target_include_directories(${core} PRIVATE "${CUDA_INCLUDE_DIR}")
        target_include_directories(${front} PRIVATE "${CUDA_INCLUDE_DIR}")
        target_include_directories(${eng} PRIVATE "${CUDA_INCLUDE_DIR}")
    endif ()
endfunction()

if (NOT VOC_GPU_BUILD_ONLY)
    gsv_add_engine("" FALSE)
endif ()

if (VOC_BUILD_GSV_GPU)
    gsv_add_engine("_cuda" TRUE)
endif ()

include("${PROJECT_SOURCE_DIR}/backend/training/synthesis/gsv/cmake/training.cmake")
if (NOT VOC_GPU_BUILD_ONLY)
    gsv_add_training("" FALSE)
endif ()
if (VOC_BUILD_GSV_GPU)
    gsv_add_training("_cuda" TRUE)
endif ()

message(STATUS "GSV integrated: CPU engine, text frontend and checkpoint I/O")

if (TARGET voc_ffmpeg AND NOT VOC_GPU_BUILD_ONLY)
    add_library(gsv_audio_av SHARED src/media/av_audio.cpp)
    target_link_libraries(gsv_audio_av PRIVATE voc_ffmpeg voc_audio)
    set_target_properties(gsv_audio_av PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY_RELEASE "${VOC_BIN_DIR}/media"
        RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${VOC_BIN_DIR}/media")
endif ()
