# ============================================================================
# GSV engine integrated into voc
# 构建合成引擎使用的静态库：
#   gsv_core / gsv_frontend / gsv_engine / gsv_model_features / rvc_checkpoint_io
# gsv_cpp 原工程不修改；Open JTalk / fastText 仍作为第三方源码/预编译依赖。
#
# VOC_BUILD_GSV_GPU=ON 时用同一套源码再编一份 *_cuda 静态库（定义 GSV_WITH_CUDA），
# 只用于产出运行时模块 voc_torch_gpu.dll；主 exe 始终链接 CPU 版，不引入 CUDA 启动依赖。
# ============================================================================
cmake_minimum_required(VERSION 4.5)

if (NOT TARGET voc_torch)
    message(FATAL_ERROR "GSV integrated: 必须在 voc_torch 定义之后 add_subdirectory(backend/models/torch/gsv/common)")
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

set(GSV_CORE_SOURCES
    src/model/encoder_source.cpp
    src/model/model_set.cpp
    src/pipeline/fp16_probe.cpp
    src/pipeline/infer.cpp
    src/pipeline/probe_pipeline.cpp
    src/pipeline/probe_verify.cpp
    src/pipeline/resample_dump.cpp
    src/pipeline/run_bundle.cpp
    src/pipeline/tolerances.cpp
    src/pipeline/v5_pipeline.cpp
    src/pipeline/v5_session.cpp
    acoustic/cache_dit.cpp
    acoustic/chunk_plan.cpp
    acoustic/features.cpp
    acoustic/sovits_checkpoint.cpp
    t2s/batch_decode.cpp
    t2s/batch_plan.cpp
    t2s/batch_t2s.cpp
    t2s/gpt_checkpoint.cpp
    t2s/semantic_decoder.cpp
    t2s/t2s_attention.cpp
    t2s/t2s_cuda_graph.cpp
    t2s/t2s_flash_cache.cpp
    reference_audio/features.cpp)


set(GSV_CHECKPOINT_IO_MODEL_SOURCES
    "${PROJECT_SOURCE_DIR}/backend/models/torch/roformer/common/roformer.cpp"
    "${PROJECT_SOURCE_DIR}/backend/models/torch/bandit/common/bandit.cpp"
    "${PROJECT_SOURCE_DIR}/backend/models/torch/demucs/htdemucs/htdemucs.cpp"
    "${PROJECT_SOURCE_DIR}/backend/models/torch/roformer/bs_roformer/hyperace.cpp"
    "${PROJECT_SOURCE_DIR}/backend/models/torch/scnet/scnet.cpp"
    "${PROJECT_SOURCE_DIR}/backend/models/torch/apollo/apollo.cpp")

set(GSV_FRONTEND_SOURCES
    src/frontend/bert_input.cpp
    src/frontend/data/gsvf.cpp
    src/frontend/en/en_clean_text.cpp
    src/frontend/en/en_common.cpp
    src/frontend/en/en_data.cpp
    src/frontend/en/en_g2p.cpp
    src/frontend/en/en_inflect.cpp
    src/frontend/en/en_normalize.cpp
    src/frontend/en/en_pos.cpp
    src/frontend/en/en_tokenizer.cpp
    src/frontend/en/en_wordsegment.cpp
    src/frontend/frontend.cpp
    src/frontend/frontend_cli.cpp
    src/frontend/ja/japanese.cpp
    src/frontend/ko/korean.cpp
    src/frontend/lang/fasttext_detector.cpp
    src/frontend/lang/lang_budoux.cpp
    src/frontend/lang/lang_detector.cpp
    src/frontend/lang/lang_splitter.cpp
    src/frontend/pre_seg.cpp
    src/frontend/utf8.cpp
    src/frontend/yue/cantonese.cpp
    src/frontend/zh/erhua.cpp
    src/frontend/zh/jieba.cpp
    src/frontend/zh/polyphone_dict.cpp
    src/frontend/zh/pypinyin.cpp
    src/frontend/zh/tone_sandhi.cpp
    src/frontend/zh/zh_g2p.cpp
    src/frontend/zh/zh_internal.cpp
    src/frontend/zh/zh_normalize.cpp)

set(GSV_API_SOURCES
    src/api/engine.cpp
    src/api/runner.cpp
    src/api/tts.cpp)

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
# suffix = "_cuda" → CUDA 版（只有 voc_torch_gpu.dll 链接，定义 GSV_WITH_CUDA）
function(gsv_add_engine suffix with_cuda)
    set(runtime "gsv_model_runtime${suffix}")
    set(features "gsv_model_features${suffix}")
    set(core "gsv_core${suffix}")
    set(front "gsv_frontend${suffix}")
    set(eng  "gsv_engine${suffix}")

    voc_library(${runtime}
        src/core/audio_decode.cpp
        src/core/gsv_i18n.cpp
        src/core/paths.cpp
        src/core/utf8.cpp
        src/core/wav.cpp
        src/model/compare.cpp
        src/model/fp16_auto.cpp
        src/model/pt_archive.cpp
        src/model/script_module.cpp
        src/model/torch_diag.cpp
        src/model/torch_env.cpp)
    target_sources(${runtime} PUBLIC FILE_SET CXX_MODULES BASE_DIRS src FILES
        src/core/paths.ixx src/core/utf8.ixx src/core/time.ixx src/model/torch_env.ixx)
    target_sources(${runtime} PUBLIC FILE_SET engine_api TYPE CXX_MODULES FILES gsv.ixx)
    target_link_libraries(${runtime} PUBLIC voc_gsv_contracts voc_torch
        PRIVATE voc_gsv_modules rvc_checkpoint_io voc_audio voc_wav voc_torch_script)
    if (TARGET SndFile::sndfile)
        target_link_libraries(${runtime} PRIVATE SndFile::sndfile)
    endif ()

    voc_library(${features} reference_audio/audio_resample.cpp text_features/features.cpp text_features/wordpiece.cpp)
    target_link_libraries(${features}
        PUBLIC ${runtime} ${front}
        PRIVATE voc_gsv_modules voc_gsv_frontend_types voc_audio_torch)

    add_library(${core} STATIC ${GSV_CORE_SOURCES})
    voc_configure_msvc(${core})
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
    target_link_libraries(${core} PUBLIC ${features} PRIVATE rvc_checkpoint_io voc_torch_script
        "${CPP_LIBS_ROOT}/Boost/lib/libboost_json-vc145-mt-s-x64-1_91.lib")

    add_library(${front} STATIC ${GSV_FRONTEND_SOURCES})
    voc_configure_msvc(${front})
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

    add_library(${eng} STATIC ${GSV_API_SOURCES})
    voc_configure_msvc(${eng})
    target_include_directories(${eng} PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/src" "${PROJECT_SOURCE_DIR}")
    target_link_libraries(${eng} PUBLIC ${core} ${front})
    target_link_libraries(${eng}
        PRIVATE voc_gsv_contracts voc_gsv_modules)
    target_compile_definitions(${eng} PUBLIC UNICODE _UNICODE)

    if (with_cuda)
        target_compile_definitions(${runtime} PUBLIC GSV_WITH_CUDA=1)
        target_compile_definitions(${core} PUBLIC GSV_WITH_CUDA=1)
        target_compile_definitions(${front} PUBLIC GSV_WITH_CUDA=1)
        target_compile_definitions(${eng} PUBLIC GSV_WITH_CUDA=1)
        target_include_directories(${runtime} PRIVATE "${CUDA_INCLUDE_DIR}")
        target_include_directories(${features} PRIVATE "${CUDA_INCLUDE_DIR}")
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

message(STATUS "GSV integrated: CPU engine, text frontend and checkpoint I/O")

if (TARGET voc_ffmpeg AND NOT VOC_GPU_BUILD_ONLY)
    add_library(gsv_audio_av SHARED src/media/av_audio.cpp)
    voc_configure_msvc(gsv_audio_av)
    target_link_libraries(gsv_audio_av PRIVATE voc_ffmpeg voc_audio)
    set_target_properties(gsv_audio_av PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "$<1:${VOC_BIN_DIR}/media>")
endif ()
