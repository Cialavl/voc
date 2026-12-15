# ============================================================================
# GSV 引擎（gsv_core / gsv_frontend / gsv_engine / gsv_model_runtime / gsv_model_features / gsv_device）
# 原 cmake/embed_bytes.cmake 改为下方配置期函数；原 cmake/open_jtalk.cmake 已合并到此。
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

# ---- 内嵌资源头：配置期生成（CPU / CUDA 两份引擎共用；原 cmake/embed_bytes.cmake）----
function(voc_embed_bytes input output)
    file(READ "${input}" bytes HEX)
    string(REPEAT "[0-9a-f]" 32 row)
    string(REGEX REPLACE "(${row})" "\\1\n" bytes "${bytes}")
    string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," bytes "${bytes}")
    file(CONFIGURE OUTPUT "${output}" CONTENT "@bytes@\n" @ONLY)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${input}")
endfunction()
set(GSV_JYUTPING_TRIE "${CPP_LIBS_ROOT}/tojyutping/data/trie.txt")
set(GSV_JYUTPING_HEADER "${CMAKE_CURRENT_BINARY_DIR}/jyutping_trie.inc")
voc_embed_bytes("${GSV_JYUTPING_TRIE}" "${GSV_JYUTPING_HEADER}")
set(GSV_EMBEDDED_HEADERS "${GSV_JYUTPING_HEADER}")
foreach (resource IN ITEMS table.csv idioms.txt)
    set(source "${CPP_LIBS_ROOT}/g2pk2/data/${resource}")
    set(header "${CMAKE_CURRENT_BINARY_DIR}/ko_${resource}.inc")
    voc_embed_bytes("${source}" "${header}")
    list(APPEND GSV_EMBEDDED_HEADERS "${header}")
endforeach ()

# ---- 第三方：Open JTalk：优先预编译静态包，否则从本地源码构建（原 cmake/open_jtalk.cmake）----
set(GSV_OPENJTALK_SDK "${CPP_LIBS_ROOT}/openjtalk" CACHE PATH
    "预编译 Open JTalk 静态包（openjtalk.lib + hts_engine_API.lib + include）")
set(GSV_OPENJTALK_PREBUILT FALSE)
if (EXISTS "${GSV_OPENJTALK_SDK}/include/text2mecab.h" AND EXISTS "${GSV_OPENJTALK_SDK}/lib/openjtalk.lib"
    AND EXISTS "${GSV_OPENJTALK_SDK}/lib/hts_engine_API.lib")
    add_library(openjtalk INTERFACE)
    target_include_directories(openjtalk INTERFACE "${GSV_OPENJTALK_SDK}/include")
    target_link_libraries(openjtalk INTERFACE
        "${GSV_OPENJTALK_SDK}/lib/openjtalk.lib"
        "${GSV_OPENJTALK_SDK}/lib/hts_engine_API.lib"
        winmm)
    set(GSV_OPENJTALK_PREBUILT TRUE)
    message(STATUS "openjtalk: 使用预编译包 ${GSV_OPENJTALK_SDK}")
else ()
    set(GSV_OPENJTALK_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/out/deps/pyopenjtalk-0.4.1/lib/open_jtalk/src"
        CACHE PATH "Open JTalk 1.11 native frontend source directory")
    if (NOT EXISTS "${GSV_OPENJTALK_SOURCE}/CMakeLists.txt")
        message(FATAL_ERROR "缺少本地 Open JTalk。请设置 GSV_OPENJTALK_SDK 或 GSV_OPENJTALK_SOURCE。")
    endif ()
    # The upstream CMake writes mecab/src/config.h beside its sources.
    # Give each build tree its own copy so CPU and CUDA can configure in parallel.
    file(COPY "${GSV_OPENJTALK_SOURCE}/" DESTINATION "${CMAKE_CURRENT_BINARY_DIR}/open_jtalk_sources"
        PATTERN "config.h" EXCLUDE)
    set(GSV_OPENJTALK_SOURCE "${CMAKE_CURRENT_BINARY_DIR}/open_jtalk_sources")
    add_subdirectory("${GSV_OPENJTALK_SOURCE}" "${CMAKE_CURRENT_BINARY_DIR}/open_jtalk" EXCLUDE_FROM_ALL)
    set_target_properties(openjtalk PROPERTIES ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
    target_compile_definitions(openjtalk PRIVATE NOMINMAX)
    target_compile_options(openjtalk PRIVATE /wd4267 /wd4244 /wd4305)
    message(STATUS "openjtalk: 从源码构建（${GSV_OPENJTALK_SOURCE}）")
endif ()

# 把 Open JTalk 挂到某个 gsv_frontend 变体（CPU 版和 CUDA 版共用同一个静态库）
function(gsv_attach_openjtalk target)
    if (NOT GSV_OPENJTALK_PREBUILT)
        foreach (module jpcommon mecab/src mecab2njd njd njd2jpcommon njd_set_accent_phrase
                njd_set_accent_type njd_set_digit njd_set_long_vowel njd_set_pronunciation
                njd_set_unvoiced_vowel text2mecab)
            target_include_directories(${target} PRIVATE "${GSV_OPENJTALK_SOURCE}/${module}")
        endforeach ()
    endif ()
    target_link_libraries(${target} PUBLIC openjtalk)
endfunction()

set(GSV_CORE_SOURCES
    src/model/encoder_source.cpp
    src/model/model_set.cpp
    src/pipeline/infer.cpp
    src/pipeline/probe_pipeline.cpp
    src/pipeline/probe_verify.cpp
    src/pipeline/resample_dump.cpp
    src/pipeline/run_bundle.cpp
    src/pipeline/tolerances.cpp
    src/pipeline/v5_pipeline.cpp
    acoustic/cache_dit.cpp
    acoustic/chunk_plan.cpp
    acoustic/features.cpp
    acoustic/sovits_checkpoint.cpp
    t2s/batch_decode.cpp
    t2s/batch_plan.cpp
    t2s/gpt_checkpoint.cpp
    t2s/semantic_decoder.cpp
    t2s/t2s_flash_cache.cpp
    reference_audio/features.cpp)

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

voc_library(gsv_model_runtime
    src/core/audio_decode.cpp
    src/core/gsv_i18n.cpp
    src/core/paths.cpp
    src/core/utf8.cpp
    src/core/wav.cpp
    src/model/compare.cpp
    src/model/pt_archive.cpp
    src/model/script_module.cpp
    src/model/torch_diag.cpp
    src/model/torch_env.cpp)
target_sources(gsv_model_runtime PUBLIC FILE_SET CXX_MODULES BASE_DIRS src FILES
    src/core/paths.ixx src/core/utf8.ixx src/core/time.ixx src/model/torch_env.ixx)
target_sources(gsv_model_runtime PUBLIC FILE_SET engine_api TYPE CXX_MODULES FILES gsv.ixx)
target_link_libraries(gsv_model_runtime PUBLIC voc_gsv_contracts
    PRIVATE voc_torch voc_gsv_modules rvc_checkpoint_io voc_audio voc_wav voc_torch_script)

voc_library(gsv_model_features reference_audio/audio_resample.cpp text_features/features.cpp text_features/wordpiece.cpp)
target_link_libraries(gsv_model_features
    PUBLIC gsv_model_runtime gsv_frontend
    PRIVATE voc_torch voc_gsv_modules voc_gsv_frontend_types voc_audio_torch voc_json)

voc_device_library(gsv_device
    SOURCES src/model/fp16_auto.cpp src/pipeline/fp16_probe.cpp src/pipeline/v5_session.cpp
            t2s/batch_t2s.cpp t2s/t2s_attention.cpp t2s/t2s_cuda_graph.cpp
    LIBRARIES voc_torch voc_gsv_modules gsv_model_runtime
    DEFINITIONS GSV_WITH_CUDA=1)

add_library(gsv_core STATIC ${GSV_CORE_SOURCES})
voc_configure_msvc(gsv_core)
target_include_directories(gsv_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/src" "${PROJECT_SOURCE_DIR}")
target_include_directories(gsv_core PRIVATE
    "${GSV_CHECKPOINT_IO}/src/models")
target_compile_definitions(gsv_core PUBLIC UNICODE _UNICODE)
target_link_libraries(gsv_core PRIVATE rvc_modules voc_torch voc_separation_models gsv_device)
target_link_libraries(gsv_core
    PUBLIC voc_gsv_contracts
    PRIVATE voc_apollo_modules voc_audio voc_audio_torch voc_bandit_modules voc_demucs_modules voc_gsv_frontend_types voc_gsv_modules voc_roformer_modules voc_scnet_modules voc_wav)
target_link_libraries(gsv_core PUBLIC gsv_model_features PRIVATE rvc_checkpoint_io voc_torch_script)

add_library(gsv_frontend STATIC ${GSV_FRONTEND_SOURCES})
voc_configure_msvc(gsv_frontend)
target_sources(gsv_frontend PUBLIC FILE_SET CXX_MODULES BASE_DIRS src/frontend FILES
    src/frontend/frontend.ixx src/frontend/pre_seg.ixx src/frontend/en/en_tokenizer.ixx)
target_link_libraries(gsv_frontend
    PUBLIC voc_gsv_frontend_types
    PRIVATE voc_g2pw_model voc_gsv_modules voc_fasttext_lid176)
target_sources(gsv_frontend PRIVATE ${GSV_EMBEDDED_HEADERS})
target_include_directories(gsv_frontend PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src" "${PROJECT_SOURCE_DIR}")
target_include_directories(gsv_frontend PRIVATE
    "${GSV_FRONTEND_DATA_DIR}" "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_definitions(gsv_frontend PUBLIC UNICODE _UNICODE)
gsv_attach_openjtalk(gsv_frontend)

add_library(gsv_engine STATIC ${GSV_API_SOURCES})
voc_configure_msvc(gsv_engine)
target_include_directories(gsv_engine PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/src" "${PROJECT_SOURCE_DIR}")
target_link_libraries(gsv_engine PUBLIC gsv_core gsv_frontend)
target_link_libraries(gsv_engine
    PRIVATE voc_torch voc_tasks voc_gsv_contracts voc_gsv_modules)
target_compile_definitions(gsv_engine PUBLIC UNICODE _UNICODE)
