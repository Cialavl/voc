add_executable(voc WIN32 main.cpp)
voc_configure_msvc(voc)
find_file(VOC_OPENMP_RUNTIME libiomp5md.dll HINTS "${ONEMPI_LIB_DIR}/../bin"
    "${LIBTORCH_ROOT}/lib" "${VOC_CT2_RUNTIME_ROOT}/bin" REQUIRED)
add_custom_command(TARGET voc POST_BUILD COMMAND "${CMAKE_COMMAND}" -E copy_if_different
    "${VOC_OPENMP_RUNTIME}" "$<TARGET_FILE_DIR:voc>" VERBATIM)
include(gui/platform/dependencies.cmake)
add_subdirectory(cli)
add_subdirectory(gui)

if (TARGET gsv_audio_av)
    add_dependencies(voc gsv_audio_av)
endif ()
if (TARGET voc_gpu_engines)
    add_dependencies(voc voc_gpu_engines)
endif ()
if (VOC_BUILD_VOC_CT2 AND VOC_CT2_STATIC AND VOC_CT2_RUNTIME_ROOT)
    foreach (ct2_dep IN ITEMS
            cublas64_13.dll cublasLt64_13.dll cudart64_13.dll
            nvrtc64_130_0.dll nvrtc-builtins64_133.dll)
        if (EXISTS "${VOC_CT2_RUNTIME_ROOT}/bin/${ct2_dep}")
            add_custom_command(TARGET voc POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${VOC_CT2_RUNTIME_ROOT}/bin/${ct2_dep}" "$<TARGET_FILE_DIR:voc>")
        endif ()
    endforeach ()
endif ()

if (EXISTS "${GSV_ROOT}/out/bin/media")
    add_custom_command(TARGET voc POST_BUILD COMMAND "${CMAKE_COMMAND}"
        "-DSOURCE=${GSV_ROOT}/out/bin/media" "-DDESTINATION=$<TARGET_FILE_DIR:voc>/media"
        -P "${PROJECT_SOURCE_DIR}/backend/models/torch/gsv/common/src/media/copy_media.cmake" VERBATIM)
endif ()
if(TARGET SndFile::sndfile)
    add_custom_command(TARGET voc POST_BUILD COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        "${GSV_SNDFILE_ROOT}/COPYING.libsndfile" "$<TARGET_FILE_DIR:voc>")
endif()

target_include_directories(voc PRIVATE "${PROJECT_SOURCE_DIR}")
target_link_libraries(voc PRIVATE voc_application voc_workshop_checks
    tvlib voc_torch glfw opengl32 voc_foundation
    voc_audio voc_audio_batch_modules voc_rvc_service_modules voc_tasks
    voc_gsv_modules voc_inference voc_wav2vec2_model
    gsv_engine
    winmm ole32 shell32 shlwapi uuid comctl32 dwmapi)
# 主 exe 永远只链 CPU 版 GSV；CUDA 版只存在于 voc_torch_gpu.dll（backend/models/torch/gsv/common 的 *_cuda 目标）。
message(STATUS "gsv_engine: 主 exe 使用 CPU 版（VOC_BUILD_GSV_GPU=${VOC_BUILD_GSV_GPU} 只影响 voc_torch_gpu.dll）")
target_compile_definitions(voc PRIVATE UNICODE _UNICODE)

# 桌面应用：隐藏控制台（入口仍是标准 main()，用 /ENTRY 指定 CRT 启动桩）
set_target_properties(voc PROPERTIES CXX_SCAN_FOR_MODULES ON)
# /STACK 与 /WHOLEARCHIVE 由 tvlib 的 INTERFACE 链接选项提供（链接 tvlib 时一并带入）
target_link_options(voc PRIVATE
    /ENTRY:mainCRTStartup
    /GUARD:CF)

set_target_properties(voc PROPERTIES RUNTIME_OUTPUT_DIRECTORY "$<1:${VOC_BIN_DIR}>")

include(bundle.cmake)
include(package.cmake)
message(STATUS "voc: C++${CMAKE_CXX_STANDARD} | 产物 ${VOC_BIN_DIR}/voc.exe")

if (BUILD_TESTING)
    foreach (engine IN LISTS voc_release_engines)
        add_test(NAME "abi.${engine}" COMMAND voc_runtime_checks --abi "${engine}.dll"
            WORKING_DIRECTORY "$<TARGET_FILE_DIR:voc>")
        set_tests_properties("abi.${engine}" PROPERTIES
            ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:voc>"
            LABELS "gpu")
    endforeach ()
endif ()
