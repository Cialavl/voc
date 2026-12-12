add_executable(voc WIN32 main.cpp)
voc_configure_msvc(voc)
set(VOC_OPENMP_RUNTIME "${ONEMPI_LIB_DIR}/../bin/libiomp5md.dll")
add_custom_command(TARGET voc POST_BUILD COMMAND "${CMAKE_COMMAND}" -E copy_if_different
    "${VOC_OPENMP_RUNTIME}" "$<TARGET_FILE_DIR:voc>" VERBATIM)
include(gui/platform/dependencies.cmake)
add_subdirectory(cli)
add_subdirectory(gui)

add_custom_command(TARGET voc POST_BUILD COMMAND "${CMAKE_COMMAND}" -E copy_if_different
    "${RVC_FFMPEG_ROOT}/LICENSE.txt" "$<TARGET_FILE_DIR:voc>/LICENSE.FFmpeg.txt" VERBATIM)

target_include_directories(voc PRIVATE "${PROJECT_SOURCE_DIR}")
target_link_libraries(voc PRIVATE voc_application voc_workshop_checks
    tvlib glfw opengl32 voc_foundation
    voc_audio voc_audio_batch_modules voc_rvc_service_modules voc_tasks
    voc_gsv_zh_api voc_inference voc_wav2vec2_model
    gsv_model_runtime
    winmm ole32 shell32 shlwapi uuid comctl32 dwmapi)
# 主程序只链接 CPU 引擎，voc_bundle 同时依赖本次检测启用的 GPU DLL。
target_compile_definitions(voc PRIVATE UNICODE _UNICODE)

# 桌面应用：隐藏控制台（入口仍是标准 main()，用 /ENTRY 指定 CRT 启动桩）
set_target_properties(voc PROPERTIES CXX_SCAN_FOR_MODULES ON)
# /STACK 与 /WHOLEARCHIVE 由 tvlib 的 INTERFACE 链接选项提供（链接 tvlib 时一并带入）
target_link_options(voc PRIVATE
    /ENTRY:mainCRTStartup
    /EXPORT:voc_decode_audio_v1 /EXPORT:voc_encode_m4a_v1
    /GUARD:CF)

set_target_properties(voc PROPERTIES RUNTIME_OUTPUT_DIRECTORY "$<1:${VOC_BIN_DIR}>")

include(bundle.cmake)
include(package.cmake)
message(STATUS "voc: C++${CMAKE_CXX_STANDARD} | 产物 ${VOC_BIN_DIR}/voc.exe")

if (BUILD_TESTING)
    foreach (engine IN LISTS voc_gpu_targets)
        add_test(NAME "abi.${engine}" COMMAND voc_runtime_checks --abi "${engine}.dll"
            WORKING_DIRECTORY "$<TARGET_FILE_DIR:voc>")
        set_tests_properties("abi.${engine}" PROPERTIES
            ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:voc>"
            LABELS "gpu")
    endforeach ()
endif ()
