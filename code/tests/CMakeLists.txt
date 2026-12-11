add_executable(voc_runtime_checks EXCLUDE_FROM_ALL integration/runtime_checks.cpp)
target_link_libraries(voc_runtime_checks PRIVATE voc_tasks voc_audio)
set_target_properties(voc_runtime_checks PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

target_link_libraries(voc_runtime_checks
    PRIVATE voc_audio voc_inference voc_tasks voc_whisper_modules)

add_library(voc_workshop_checks STATIC integration/workshop_checks.cpp)
target_sources(voc_workshop_checks PUBLIC FILE_SET CXX_MODULES FILES integration/workshop_checks.ixx)
target_link_libraries(voc_workshop_checks PUBLIC voc_workshop PRIVATE
    voc_audio voc_wav voc_inference voc_foundation voc_workshop_emotion voc_longcat_profile voc_torch)
target_link_libraries(voc PRIVATE voc_workshop_checks)
