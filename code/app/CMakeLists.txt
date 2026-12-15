# 声匠工作台桌面程序（原 bundle.cmake、package.cmake、gui/platform/dependencies.cmake、
# package_extras.cmake.in 已合并到此 CMakeLists.txt）。
add_executable(voc WIN32 main.cpp)
voc_configure_msvc(voc)
set(VOC_OPENMP_RUNTIME "${ONEMPI_LIB_DIR}/../bin/libiomp5md.dll")
add_custom_command(TARGET voc POST_BUILD COMMAND "${CMAKE_COMMAND}" -E copy_if_different
    "${VOC_OPENMP_RUNTIME}" "$<TARGET_FILE_DIR:voc>" VERBATIM)

# ---- MKUI（SDL3 + Vulkan）SDK（原 gui/platform/dependencies.cmake）----
set(MKUI_ROOT "${CPP_LIBS_ROOT}/mkui" CACHE PATH "MKUI SDL3 + Vulkan 安装包")
set(SDL3_DIR "${CPP_LIBS_ROOT}/SDL3/cmake" CACHE PATH "SDL3 静态 SDK 的 CMake 配置目录")
set(Vulkan_ROOT "C:/VulkanSDK/1.4.363.1" CACHE PATH "Vulkan SDK 根目录")
find_package(mkui CONFIG REQUIRED PATHS "${MKUI_ROOT}" NO_DEFAULT_PATH)

add_subdirectory(cli)
add_subdirectory(gui)

add_custom_command(TARGET voc POST_BUILD COMMAND "${CMAKE_COMMAND}" -E copy_if_different
    "${RVC_FFMPEG_ROOT}/LICENSE.txt" "$<TARGET_FILE_DIR:voc>/LICENSE.FFmpeg.txt" VERBATIM)

target_include_directories(voc PRIVATE "${PROJECT_SOURCE_DIR}")
target_link_libraries(voc PRIVATE voc_application voc_workshop_checks
    voc_longcat_service voc_foundation
    voc_audio voc_audio_batch_modules voc_rvc_service_modules voc_rvc_model_tools voc_tasks
    voc_gsv_zh_api voc_inference voc_wav2vec2_model
    gsv_model_runtime
    winmm ole32 shell32 shlwapi uuid dwmapi d3d11 windowsapp delayimp)
# 主程序只链接 CPU 引擎，voc_bundle 同时依赖本次检测启用的 GPU DLL。
target_compile_definitions(voc PRIVATE UNICODE _UNICODE)

# 桌面应用：隐藏控制台（入口仍是标准 main()，用 /ENTRY 指定 CRT 启动桩）
set_target_properties(voc PROPERTIES CXX_SCAN_FOR_MODULES ON)
# /STACK 与 /WHOLEARCHIVE 由 tvlib 的 INTERFACE 链接选项提供（经 voc_longcat_service 私有链接传入）
target_link_options(voc PRIVATE
    # 命令行和无窗口任务不要求系统预装 Vulkan 运行库。
    /DELAYLOAD:vulkan-1.dll
    /DELAYLOAD:d3d11.dll
    /ENTRY:mainCRTStartup
    /EXPORT:voc_decode_audio_v1 /EXPORT:voc_encode_m4a_v1
    /GUARD:CF)

set_target_properties(voc PROPERTIES RUNTIME_OUTPUT_DIRECTORY "$<1:${VOC_BIN_DIR}>")

# ---- 组合目标（原 bundle.cmake）：DLL 与主程序直接输出到同一目录，由 Ninja 统一调度 ----
add_custom_target(voc_bundle ALL DEPENDS voc ${voc_gpu_targets})

# 默认 install 只发布应用。正式目录的并发锁和清单不影响 --prefix 临时安装。
set(voc_runtime COMPONENT VocRuntime)
install(CODE "
    cmake_path(CONVERT \"\${CMAKE_INSTALL_PREFIX}\" TO_CMAKE_PATH_LIST CMAKE_INSTALL_PREFIX NORMALIZE)
    if (CMAKE_INSTALL_PREFIX STREQUAL \"${dist_dir}\" AND \"\$ENV{DESTDIR}\" STREQUAL \"\")
        file(LOCK \"${workspace}/dist/.voc-package.lock\" GUARD PROCESS)
    endif ()" ${voc_runtime})
install(TARGETS voc RUNTIME DESTINATION . ${voc_runtime})
install(FILES "${VOC_FUNASR_SOURCE_DIR}/LICENSE" DESTINATION funasr RENAME LICENSE.FunASR.txt ${voc_runtime})
install(FILES "${PROJECT_SOURCE_DIR}/backend/inference/backends/llama_cpp/LICENSE.llama.cpp.txt"
    DESTINATION funasr ${voc_runtime})
install(FILES "${PROJECT_SOURCE_DIR}/backend/models/onnxruntime/ct_transformer/LICENSE.sherpa-onnx.txt"
    DESTINATION . ${voc_runtime})
install(FILES "${CMAKE_CURRENT_LIST_DIR}/README.txt" DESTINATION . ${voc_runtime})
if (voc_gpu_targets)
    install(TARGETS ${voc_gpu_targets} RUNTIME DESTINATION . ${voc_runtime})
    foreach (dll IN ITEMS cublas64_13.dll cublasLt64_13.dll cudart64_13.dll
            nvrtc64_130_0.dll nvrtc-builtins64_133.dll)
        install(FILES "${VOC_BIN_DIR}/${dll}" DESTINATION . OPTIONAL ${voc_runtime})
    endforeach ()
endif ()
install(FILES "${VOC_OPENMP_RUNTIME}" DESTINATION . ${voc_runtime})
install(FILES "${VOC_BIN_DIR}/COPYING.libsndfile"
    DESTINATION . OPTIONAL ${voc_runtime})
install(FILES "${RVC_FFMPEG_ROOT}/LICENSE.txt" DESTINATION . RENAME LICENSE.FFmpeg.txt ${voc_runtime})
if (TARGET rvc AND EXISTS "${RVC_YAML_ROOT}/lib/yaml-cpp.lib" AND EXISTS "${RVC_YAML_ROOT}/include/yaml-cpp/yaml.h")
    install(FILES "${PROJECT_SOURCE_DIR}/resources/rvc/LICENSE.yaml-cpp.txt" DESTINATION . ${voc_runtime})
endif ()
install(FILES "${PROJECT_SOURCE_DIR}/resources/rvc/pymss/LICENSE.PyMSS.txt" DESTINATION . ${voc_runtime})
install(FILES "${PROJECT_SOURCE_DIR}/resources/gsv/LICENSE" DESTINATION .
    RENAME LICENSE.GPT-SoVITS.txt ${voc_runtime})
install(FILES "${workspace}/LICENSE.OpenJTalk.txt" "${workspace}/LICENSE.g2pk2.txt"
    "${workspace}/LICENSE.fastText.txt" DESTINATION . ${voc_runtime})
if (EXISTS "${CPP_LIBS_ROOT}/tojyutping/licenses/LICENSE")
    install(FILES "${CPP_LIBS_ROOT}/tojyutping/licenses/LICENSE" DESTINATION .
        RENAME LICENSE.ToJyutping.txt ${voc_runtime})
else ()
    install(FILES "${workspace}/LICENSE.ToJyutping.txt" DESTINATION . ${voc_runtime})
endif ()
set(ort_licenses "${CPP_LIBS_ROOT}/onnxruntime/licenses")
if (EXISTS "${ort_licenses}/LICENSE")
    install(FILES "${ort_licenses}/LICENSE" DESTINATION . RENAME LICENSE.ONNXRuntime.txt ${voc_runtime})
    install(FILES "${ort_licenses}/ThirdPartyNotices.txt" DESTINATION . RENAME NOTICES.ONNXRuntime.txt ${voc_runtime})
endif ()

# 只记录本次安装的文件，保留用户目录与历史产物。
string(CONFIGURE [[
if (CMAKE_INSTALL_PREFIX STREQUAL "@dist_dir@" AND "$ENV{DESTDIR}" STREQUAL "")
    set(manifest "@workspace@/dist/.voc-files")
    list(JOIN CMAKE_INSTALL_MANIFEST_FILES "\n" installed)
    file(WRITE "${manifest}.tmp" "${installed}\n")
    file(RENAME "${manifest}.tmp" "${manifest}")
endif ()
]] runtime_manifest @ONLY)
install(CODE "${runtime_manifest}" ${voc_runtime})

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
