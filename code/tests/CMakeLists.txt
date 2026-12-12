add_executable(voc_runtime_checks EXCLUDE_FROM_ALL integration/runtime_checks.cpp)
voc_configure_msvc(voc_runtime_checks)
set_target_properties(voc_runtime_checks PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

target_link_libraries(voc_runtime_checks
    PRIVATE voc_tasks voc_audio voc_wav voc_inference voc_gpu_runtime voc_rvc_service_modules voc_whisper_modules voc_gsv_contracts voc_audio_batch_modules)

add_library(voc_workshop_checks STATIC integration/workshop_checks.cpp)
voc_configure_msvc(voc_workshop_checks)
target_sources(voc_workshop_checks PUBLIC FILE_SET CXX_MODULES FILES integration/workshop_checks.ixx)
target_link_libraries(voc_workshop_checks PUBLIC voc_workshop PRIVATE
    voc_audio voc_wav voc_inference voc_foundation voc_workshop_emotion voc_longcat_profile voc_torch)

if (BUILD_TESTING)
    add_executable(voc_training_policy_checks EXCLUDE_FROM_ALL training/policy.cpp)
    voc_configure_msvc(voc_training_policy_checks)
    target_link_libraries(voc_training_policy_checks PRIVATE voc_training_policy voc_rvc_manifest)
    add_test(NAME training.policy COMMAND voc_training_policy_checks)

    set(test_assets "${PROJECT_SOURCE_DIR}/..")
    set(VOC_TEST_AUDIO "${CMAKE_CURRENT_SOURCE_DIR}/fixtures/sample.wav" CACHE FILEPATH "ASR sample WAV")
    set(VOC_TEST_FUNASR "${test_assets}/models/asr/funasr" CACHE PATH "Local FunASR GGUF directory")
    set(VOC_TEST_CT2 "${test_assets}/models/asr/whisper/ct2/medium.en" CACHE PATH "Local CT2 test model")
    set(VOC_TEST_GGML "${test_assets}/models/asr/whisper/ggml-large-v3.bin" CACHE FILEPATH "Local GGML test model")
    add_test(NAME runtime COMMAND voc_runtime_checks)
    set_tests_properties(runtime PROPERTIES
        ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:voc>")
    set(deployment_check "${CMAKE_COMMAND}" "-Dexe=$<TARGET_FILE:voc>"
        "-Dsample=${VOC_TEST_AUDIO}" "-Dfunasr=${VOC_TEST_FUNASR}" "-Dct2=${VOC_TEST_CT2}" "-Dggml=${VOC_TEST_GGML}")
    option(VOC_TEST_GUI "Run interactive desktop layout and annotation smoke checks" OFF)
    set(scenarios workspace minimal ct2 ggml funasr)
    if (VOC_TEST_GUI)
        list(APPEND scenarios gui)
    endif ()
    foreach (scenario IN LISTS scenarios)
        add_test(NAME "deployment.${scenario}" COMMAND ${deployment_check} "-Dscenario=${scenario}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/integration/deployment.cmake")
        set_tests_properties("deployment.${scenario}" PROPERTIES SKIP_REGULAR_EXPRESSION "SKIP: missing"
            TIMEOUT 600 RUN_SERIAL TRUE)
    endforeach ()
endif ()
